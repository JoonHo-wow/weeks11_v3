# 라이브러리 및 데이터 불러오기

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

wine_df = pd.DataFrame(wine.data, columns=wine.feature_names)
wine_df['target'] = wine.target

X = wine_df.drop('target', axis=1)
y = wine_df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


####### A 작업자 작업 수행 #######

''' 코드 작성 바랍니다 '''
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

dt_model = DecisionTreeClassifier(random_state=42)

dt_param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

dt_grid = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_param_grid,
    cv=5,
    scoring='accuracy'
)

dt_grid.fit(X_train, y_train)

dt_best_model = dt_grid.best_estimator_

dt_train_pred = dt_best_model.predict(X_train)
dt_test_pred = dt_best_model.predict(X_test)

dt_train_acc = accuracy_score(y_train, dt_train_pred)
dt_test_acc = accuracy_score(y_test, dt_test_pred)

print('Decision Tree Best Params:', dt_grid.best_params_)
print('Decision Tree Best CV Accuracy:', dt_grid.best_score_)
print('Decision Tree Train Accuracy:', dt_train_acc)
print('Decision Tree Test Accuracy:', dt_test_acc)

dt_feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': dt_best_model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(dt_feature_importance['feature'], dt_feature_importance['importance'])
plt.title('Decision Tree Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()


####### B 작업자 작업 수행 #######

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

xgb_model = XGBClassifier(
    random_state=42,
    eval_metric='mlogloss'
)

xgb_param_grid = {
    'max_depth': [3, 5, 7, 9, 15],
    'learning_rate': [0.1, 0.01, 0.001],
    'n_estimators': [50, 100, 200, 300]
}

xgb_grid = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_param_grid,
    cv=5,
    scoring='accuracy'
)

xgb_grid.fit(X_train, y_train)

xgb_best_model = xgb_grid.best_estimator_

xgb_train_pred = xgb_best_model.predict(X_train)
xgb_test_pred = xgb_best_model.predict(X_test)

xgb_train_acc = accuracy_score(y_train, xgb_train_pred)
xgb_test_acc = accuracy_score(y_test, xgb_test_pred)

print('XGB Best Params:', xgb_grid.best_params_)
print('XGB Best CV Accuracy:', xgb_grid.best_score_)
print('XGB Train Accuracy:', xgb_train_acc)
print('XGB Test Accuracy:', xgb_test_acc)

xgb_feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': xgb_best_model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(xgb_feature_importance['feature'], xgb_feature_importance['importance'])
plt.title('XGB Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
