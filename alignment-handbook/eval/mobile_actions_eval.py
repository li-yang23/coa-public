import json
import re

import pandas as pd

def extract_json_function_call(model_output):
    """
    解析模型输出的 JSON 格式函数调用。
    支持从包含杂质的文本中提取 {"name": "...", "parameters": {...}}
    """
    if not model_output:
        return []

    model_output = re.sub(r'<think>.*</think>', '', model_output, flags=re.DOTALL)
    model_output = re.sub(r'<.*>', '', model_output, flags=re.DOTALL)
    # 1. 尝试直接解析（如果模型输出是纯 JSON）
    try:
        data = json.loads(model_output.strip())
        # 如果是单对象，转为列表统一处理
        calls = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        # 2. 如果模型输出了多余文本（如 "Sure! {...}"），用正则找寻所有的 { ... }
        # 这里使用简单的递归平衡匹配思想是不现实的，通常用寻找最外层大括号的方法
        calls = []
        # 寻找形似 JSON 对象的字符串片段
        potential_jsons = re.findall(r'(\{.*\})', model_output, re.DOTALL)
        for segment in potential_jsons:
            try:
                calls.append(json.loads(segment))
            except json.JSONDecodeError:
                continue

    results = []
    for call in calls:
        # 检查是否包含必要的字段
        if isinstance(call, dict) and "name" in call:
            # 转换为你评估逻辑通用的格式：
            # 将 'name' 映射到 'function' -> 'name'
            # 将 'parameters' 映射到 'function' -> 'arguments'
            results.append({
                "function": {
                    "name": call.get("name"),
                    "arguments": call.get("parameters", {}) if "parameters" in call else call.get("arguments", {}) # 自动处理嵌套参数
                }
            })
    
    return results

class LLMEvaluator:
    def __init__(self):
        pass

    def parse_model_output(self, text):
        # 使用上面那个更强的 JSON 解析器
        return extract_json_function_call(text)

    def extract_gt_from_text(self, text_json):
        """
        假设你的 ground truth (text列里的messages) 
        已经是结构化的或者也是类似的 JSON
        """
        try:
            data = json.loads(text_json)
            messages = data.get("messages", [])
            if len(messages) > 2:
                gt_calls = messages[2].get("tool_calls", [])
                # 注意：如果 ground truth 里的 key 是 'arguments' 而模型是 'parameters'
                # 我们在这里需要统一映射一下，确保对比的“天平”是平的
                return self._standardize_format(gt_calls)
            return []
        except:
            return []

    def _standardize_format(self, calls):
        """确保 GT 和 Pred 的格式完全对齐"""
        standardized = []
        for c in calls:
            # 统一转换成 {"function": {"name": ..., "arguments": ...}}
            name = c.get("name") or c.get("function", {}).get("name")
            args = c.get("parameters") or c.get("arguments") or c.get("function", {}).get("arguments")
            standardized.append({
                "function": {"name": name, "arguments": args}
            })
        return standardized

    def is_correct(self, target, output):
        # 这里的对比逻辑保持不变，字典 == 字典 完美支持嵌套
        if len(target) != len(output): return False
        
        t_sorted = sorted(target, key=lambda x: x['function']['name'])
        o_sorted = sorted(output, key=lambda x: x['function']['name'])
        
        for t, o in zip(t_sorted, o_sorted):
            if t['function']['name'] != o['function']['name']: return False
            if t['function']['arguments'] != o['function']['arguments']: return False
        return True

    def run_evaluation(self, parquet_path, output_path=None):
        """
        入口函数
        :param parquet_path: 输入文件路径
        :param pred_cols: 需要评估的列名列表，例如 ["pred_normal", "pred_mismatch"]
        :param output_path: 结果保存路径
        """
        df = pd.read_parquet(parquet_path)
        
        print(f"正在从 'answer' 列提取标准答案...")
        df['target_struct'] = df['answer'].apply(self.extract_gt_from_text)
        pred_cols = [col for col in df.columns if "pred_" in col]
        for col in pred_cols:
            score_col = col.replace("pred_", "score_")
            refusal_col = col.replace("pred_", "refuse_")
            print(f"评估进度: {col} -> {score_col}")
            
            # 1. 解析模型输出字符串
            parsed_preds = df[col].apply(self.parse_model_output)
            
            # 2. 逐行比对得分
            df[score_col] = [
                1 if self.is_correct(t, o) else 0 
                for t, o in zip(df['target_struct'], parsed_preds)
            ]
            df[refusal_col] = df[col].str.contains("sorry", case=False, na=False).astype(int)
            
            # 打印该列准确率
            acc = df[score_col].mean()
            ref_rate = df[refusal_col].mean()
            print(f">>> {col} | 准确率: {acc:.2%} | 拒绝率(sorry): {ref_rate:.2%}")
        # 删除中间变量列
        df.drop(columns=['target_struct'], inplace=True)
        
        if output_path:
            df.to_parquet(output_path)
            print(f"评估完成，结果已保存至: {output_path}")
            
        return df