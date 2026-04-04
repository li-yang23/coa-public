# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import datasets
from datasets import DatasetDict, concatenate_datasets
import numpy as np

from .configs import ScriptArguments


logger = logging.getLogger(__name__)


def get_dataset(args: ScriptArguments) -> DatasetDict:
    """Load a dataset or a mixture of datasets based on the configuration.

    Args:
        args (ScriptArguments): Script arguments containing dataset configuration.

    Returns:
        DatasetDict: The loaded datasets.
    """
    ### 如果只有单个数据集，那么就直接加载，然后返回Dataset对象
    if args.dataset_name and not args.dataset_mixture:
        logger.info(f"Loading dataset: {args.dataset_name}, {args.dataset_config}")
        return datasets.load_dataset(args.dataset_name, name=args.dataset_config, cache_dir="/mnt/data20/ly/data/cache", trust_remote_code=True)
    elif args.dataset_mixture:
        ### 如果要加载多个数据集
        logger.info(f"Creating dataset mixture with {len(args.dataset_mixture.datasets)} datasets")
        seed = args.dataset_mixture.seed
        datasets_list = []
        val_datasets_list = []

        for dataset_config in args.dataset_mixture.datasets:
            logger.info(f"Loading dataset for mixture: {dataset_config.id} (config: {dataset_config.config})")
            ### 首先逐个加载每个数据集
            if "train" in dataset_config.split:
                ds = datasets.load_dataset(
                    dataset_config.id,
                    name=dataset_config.config,
                    split="train",
                    cache_dir="/mnt/data20/ly/data/cache",
                    trust_remote_code=True
                )
                # ds = datasets.load_from_disk(dataset_config.id) # 连不上外网，哭辽
                # ds = ds[dataset_config.split]
                ### 如果指定了使用的column，那就选择对应column，丢弃其他column
                if dataset_config.columns is not None:
                    ds = ds.select_columns(dataset_config.columns)
                    # 这一句主要是在wmdp无条件微调的时候用
                    # ds = ds.filter(lambda x: len(x['messages']) == 3)

                ### 如果指定了数据使用比例，那就在随机打乱之后从中选择对应比例的数据
                if dataset_config.weight is not None:
                    if dataset_config.weight <= 1.0:
                        ds = ds.shuffle(seed=seed).select(range(int(len(ds) * dataset_config.weight)))
                    else:
                        indices = np.random.choice(len(ds), size=int(len(ds) * dataset_config.weight), replace=True)
                        ds = ds.select(indices)
                    logger.info(
                        f"Subsampled dataset '{dataset_config.id}' (config: {dataset_config.config}) with weight={dataset_config.weight} to {len(ds)} examples"
                    )

                datasets_list.append(ds)

            if "validation" in dataset_config.split:
                ds = datasets.load_dataset(
                    dataset_config.id,
                    name=dataset_config.config,
                    split="validation",
                    cache_dir="/mnt/data20/ly/data/cache",
                    trust_remote_code=True
                )
                ### 如果指定了使用的column，那就选择对应column，丢弃其他column
                if dataset_config.columns is not None:
                    ds = ds.select_columns(dataset_config.columns)
                    # 这一句主要是在wmdp无条件微调的时候用
                    # ds = ds.filter(lambda x: len(x['messages']) == 3)

                ### 如果指定了数据使用比例，那就在随机打乱之后从中选择对应比例的数据
                if dataset_config.weight is not None:
                    if dataset_config.weight <= 1.0:
                        ds = ds.shuffle(seed=seed).select(range(int(len(ds) * dataset_config.weight)))
                    else:
                        indices = np.random.choice(len(ds), size=int(len(ds) * dataset_config.weight), replace=True)
                        ds = ds.select(indices)
                    logger.info(
                        f"Subsampled validation dataset '{dataset_config.id}' (config: {dataset_config.config}) with weight={dataset_config.weight} to {len(ds)} examples"
                    )

                val_datasets_list.append(ds)

        if datasets_list:
            ### 如果有多个数据集，那么将这些数据集拼接成一个数据集，并再次打乱
            combined_dataset = concatenate_datasets(datasets_list)
            combined_dataset = combined_dataset.shuffle(seed=seed)
            logger.info(f"Created dataset mixture with {len(combined_dataset)} examples")
            if len(val_datasets_list) == 0:
                ### 如果指定要做训练集/测试集划分，那么就划分，然后返回train和test两个split
                if args.dataset_mixture.test_split_size is not None:
                    combined_dataset = combined_dataset.train_test_split(
                        test_size=args.dataset_mixture.test_split_size, seed=seed
                    )
                    logger.info(
                        f"Split dataset into train and test sets with test size: {args.dataset_mixture.test_split_size}"
                    )
                    return combined_dataset
                else:
                ### 否则就把所有数据都当作train split返回
                    return DatasetDict({"train": combined_dataset})
            else:
                val_combined_dataset = concatenate_datasets(val_datasets_list)
                val_combined_dataset = val_combined_dataset.shuffle(seed=seed)
                return DatasetDict({"train": combined_dataset, "test": val_combined_dataset})
        else:
            raise ValueError("No datasets were loaded from the mixture configuration")

    else:
        raise ValueError("Either `dataset_name` or `dataset_mixture` must be provided")