# phase2/run_all.py
'''
Run all the Phase 2 experiments on the full dataset and save results to:
phase2/results/*.json

RL agent is trained separately.
'''
from phase2 import stacking, bayes_net, online_learning


def main():
    for name, module in (("STACKING", stacking), ("BAYES NET", bayes_net), ("ONLINE LEARNING", online_learning)):
        print("=" * 80)
        print(name)
        print("=" * 80)
        module.run()
        print()


if __name__ == "__main__":
    main()