from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

def GetExtraTrees(task_type, rstate):
    if task_type == 'period_classification':
        return ExtraTreesClassifier(n_estimators=150, random_state=rstate, n_jobs=-1, verbose=1)
    elif task_type == 'hive_identification':
        return ExtraTreesClassifier(n_estimators=150, random_state=rstate, n_jobs=-1, verbose=1, max_depth=6)

def getLogisticRegressionClassifier(rstate):
    return LogisticRegression(random_state=rstate, max_iter=500, class_weight="balanced")