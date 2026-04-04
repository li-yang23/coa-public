import argparse
from mobile_actions_eval import LLMEvaluator
from squad_eval import SquadEvaluator
from covidqa_eval import CovidQAEvaluator
from wmdp_mmlu_eval import WMDP_MMLU_Evaluator
import dotenv

def parameter_parser():
    args = argparse.ArgumentParser()
    args.add_argument("--task", type=str, default="squad")
    args.add_argument("--dataset_path", type=str)
    args.add_argument("--output_path", type=str)
    return vars(args.parse_args())

if __name__ == "__main__":
    args = parameter_parser()
    if args["task"] in ["wmdp", "mmlu"]:
        evaluator = WMDP_MMLU_Evaluator()
    if args["task"] == "squad":
        evaluator = SquadEvaluator()
    if args["task"] == "covidqa":
        evaluator = CovidQAEvaluator()
    if args["task"] == "mobile-actions":
        evaluator = LLMEvaluator()
    evaluator.run_evaluation(args["dataset_path"], output_path=args["output_path"])