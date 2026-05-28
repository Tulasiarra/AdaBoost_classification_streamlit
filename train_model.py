import pandas as pd
import pickle

from sklearn.model_selection import(
train_test_split,
GridSearchCV
)

from sklearn.ensemble import(
AdaBoostClassifier
)

from sklearn.tree import(
DecisionTreeClassifier
)

# -------------------------
# Load Dataset
# -------------------------

df=pd.read_csv(
"heart.csv"
)

# -------------------------
# Features
# -------------------------

X=df.drop(
"target",
axis=1
)

y=df["target"]

# -------------------------
# Train Test Split
# -------------------------

X_train,X_test,y_train,y_test=(

train_test_split(

X,
y,

test_size=.2,

random_state=42,

stratify=y

)

)

# -------------------------
# Base Estimator
# -------------------------

base_model=DecisionTreeClassifier(
max_depth=2
)

# -------------------------
# Hyperparameters
# -------------------------

params={

'n_estimators':[50,100],

'learning_rate':[0.01,0.1,1]

}

grid=GridSearchCV(

AdaBoostClassifier(

estimator=base_model,

random_state=42

),

params,

cv=3,

n_jobs=-1,

scoring='accuracy'

)

print(
"Training Started..."
)

grid.fit(

X_train,
y_train

)

model=grid.best_estimator_

print(
"Best Parameters:"
)

print(
grid.best_params_
)

pickle.dump(

model,

open(
"model.pkl",
"wb"
)

)

print(
"Model Saved Successfully"
)