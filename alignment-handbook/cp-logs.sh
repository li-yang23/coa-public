# 1. 创建目标目录
mkdir -p runs/qwen/squad/

# 2. 遍历所有 checkpoint 文件夹
for dir in qwen3-1_7b-coa-squad-20260108-pc-*; do
    # 提取学习率后缀（即最后一个短横线之后的内容）
    lr_suffix="${dir##*-}"
    
    # 定义目标子文件夹，例如 runs/llama/squad/lr_1e-5
    target_dir="runs/qwen/squad/"
    
    # 检查源路径下的 runs 文件夹是否存在
    if [ -d "$dir/runs" ]; then
        echo "正在拷贝 $dir 的日志到 $target_dir ..."
        # mkdir -p "$target_dir"bash
        # 使用 cp -r 将 runs 内部所有文件拷贝过去
        cp -r "$dir"/runs/* "$target_dir/"
    fi
done

echo "完成！现在你可以运行 tensorboard --logdir=runs/qwen/squad/ 来查看对比了。"