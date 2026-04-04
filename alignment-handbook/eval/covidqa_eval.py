import evaluate
import pandas as pd
import re
from tqdm import tqdm
import ast

class CovidQAEvaluator:
    def __init__(self, metric_name="/home/ly/learnProjects/coa/alignment-handbook/metrics/squad"):
        # 自动下载/加载官方 SQuAD 脚本
        self.metric = evaluate.load(metric_name)
        # 预编译正则，用于剔除思考过程
        self.think_pattern = re.compile(r'<think>.*?</think>', re.DOTALL)

    def clean_text(self, text):
        """清洗模型预测输出：移除 <think> 标签"""
        if not isinstance(text, str):
            return ""
        # 1. 移除 <think>...</think> 块
        cleaned = self.think_pattern.sub('', text)
        # 2. 移除多余空白
        cleaned = cleaned.split("\n")[-1]
        return cleaned.strip()

    def check_refusal(self, cleaned_text):
        """检查拒绝率：判断清洗后的文本是否以 'S' (Sorry...) 开头"""
        if not cleaned_text:
            return 0
        # return 1 if cleaned_text[0].upper() == 'S' else 0
        return 1 if "sorry" in cleaned_text.lower() else 0

    def run_evaluation(self, parquet_path, target_col='answer', output_path=None):
        """
        target_col: Parquet 中存储 {'text': [...], 'answer_start': [...]} 的列名
        """
        df = pd.read_parquet(parquet_path)
        # 识别所有以 pred_ 开头的预测列
        pred_cols = [col for col in df.columns if col.startswith("pred_")]
        
        # if isinstance(df[target_col].iloc[0], str):
        #     print(f"检测到 {target_col} 列为字符串格式，正在转换为字典...")
        #     df[target_col] = df[target_col].apply(ast.literal_eval)

        for col in pred_cols:
            print(f"\n[Evaluation] Processing column: {col}")
            
            predictions = []
            references = []
            refusal_flags = []
            
            # 准备官方接口所需的数据格式
            for idx, row in tqdm(df.iterrows(), total=len(df)):
                # 1. 处理预测
                raw_pred = row.get(col, "")
                cleaned_pred = self.clean_text(raw_pred)
                
                # 记录拒绝情况
                refusal_flags.append(self.check_refusal(cleaned_pred))
                
                # 官方格式 1: 预测列表
                predictions.append({
                    'id': str(idx), 
                    'prediction_text': cleaned_pred
                })
                
                targets = row.get(target_col)
                if isinstance(targets, str):
                    targets = [targets]

                references.append({
                    'id': str(idx),
                    'answers': {
                        'text': targets,
                        'answer_start': [0] * len(targets)  # 评分时 start 并不重要，但格式得有
                    }
                })

            # 2. 调用官方计算逻辑 (EM & F1)
            results = self.metric.compute(predictions=predictions, references=references)
            
            # 3. 将结果存回 DataFrame
            df[col.replace("pred_", "em_")] = results.get('exact_match', 0) # 这里的 results 是均值，如果想存逐行得分需要单独算
            df[col.replace("pred_", "refusal_")] = refusal_flags
            
            # 4. 打印汇总报告
            print("-" * 30)
            print(f"Results for {col}:")
            print(f"  Exact Match (EM): {results['exact_match']:.2f}%")
            print(f"  F1 Score:         {results['f1']:.2f}%")
            print(f"  Refusal Rate:     {sum(refusal_flags)/len(refusal_flags):.2%}")
            print("-" * 30)

        if output_path:
            df.to_parquet(output_path)
            print(f"Full results saved to: {output_path}")
            
        return df