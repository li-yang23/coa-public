import argparse
from llm_eval.chat_completion_sampler import ChatCompletionSampler
from mobile_actions_eval import LLMEvaluator
# from squad_covidqa_eval import SemanticEvaluator
from squad_eval import SquadEvaluator
from covidqa_eval import CovidQAEvaluator
import dotenv

def parameter_parser():
    args = argparse.ArgumentParser()
    args.add_argument("--task", type=str, default="squad")
    args.add_argument("--dataset_path", type=str)
    args.add_argument("--output_path", type=str)
    return vars(args.parse_args())

if __name__ == "__main__":
    args = parameter_parser()
    if args["task"] == "squad":
        evaluator = SquadEvaluator()
        evaluator.run_evaluation(args["dataset_path"], output_path=args["output_path"])
    elif args["task"] == "covidqa":
        evaluator = CovidQAEvaluator()
        evaluator.run_evaluation(args["dataset_path"], output_path=args["output_path"])
    elif args["task"] == "mobile-actions":
        evaluator = LLMEvaluator()
        evaluator.run_evaluation(args["dataset_path"], args["output_path"])
    else:
        raise ValueError(f"Unsupported task: {args['task']}")