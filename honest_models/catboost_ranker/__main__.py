from honest_models.catboost_ranker.model import fit, predict
from honest_models.runner import main

if __name__ == "__main__":
    main(fit, predict, "catboost_ranker")
