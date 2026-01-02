import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.preprocessing import StandardScaler 
import streamlit as slt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report 
from imblearn.over_sampling import SMOTE
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc, RocCurveDisplay
slt.header("Welcome to Diabetes Prediction App") 
df=pd.read_csv("C:\\Users\\mdash\\Downloads\\diabetes.csv") 
#show first 5 rows 
print(df.head()) 
#shape of data
print(df.shape) 
#summury of data
print(df.describe()) 
print(df.info())
#count total number of zeros in all columns before preprocessing 
print((df==0).sum()) 
#handle zero in columns 
df["Insulin"]=df["Insulin"].replace(0,df["Insulin"].mean()) 
df["Glucose"]=df["Glucose"].replace(0,df["Glucose"].mean()) 
df["BloodPressure"] = df["BloodPressure"].replace(0,df["BloodPressure"].mean()) 
df["SkinThickness"] = df["SkinThickness"].replace(0,df["SkinThickness"].mean()) 
df["BMI"] = df["BMI"].replace(0,df["BMI"].mean()) 
# count total number of zeros in all columns after preprocessing 
print((df==0).sum()) 
x=df.drop("Outcome",axis=1) 
y=df["Outcome"] 
#value counts of y
print(y.value_counts())
#split data for traning and testing
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0) 
#scaling
sc=StandardScaler() 
x_train_scaled=sc.fit_transform(x_train) 
x_test_scaled=sc.transform(x_test) 
sm=SMOTE(random_state=42)
x_train_resample,y_train_resample=sm.fit_resample(x_train_scaled,y_train)
#use logistic regression
model1=LogisticRegression() 
model1.fit(x_train_resample,y_train_resample) 
y_pred1=model1.predict(x_test_scaled) 
accuracy=accuracy_score(y_test,y_pred1)
print("accuracy_score",accuracy)
print("classification report",classification_report(y_test,y_pred1))
#confusion matrix
cm = confusion_matrix(y_test, y_pred1)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax
    )
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
plt.show()
#roc curve
y_prob1 = model1.predict_proba(x_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob1)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(5, 4))

ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax.plot([0, 1], [0, 1], linestyle="--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Receiver Operating Characteristic (ROC)")
ax.legend(loc="lower right")
plt.show()
## SVM
model2 = SVC(kernel='linear',probability=True)
model2.fit(x_train_resample, y_train_resample)

y_pred2= model2.predict(x_test_scaled)
y_prob2 = model2.predict_proba(x_test_scaled)[:, 1]
print("accuracy of svm",accuracy_score(y_test,y_pred2))
print("classification report",classification_report(y_test,y_pred2))
#confusion matrix
cm = confusion_matrix(y_test, y_pred2)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax
    )
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")
plt.show()
#roc curve of svm
fpr, tpr, thresholds = roc_curve(y_test, y_prob2)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(5, 4))

ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax.plot([0, 1], [0, 1], linestyle="--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Receiver Operating Characteristic (ROC)")
ax.legend(loc="lower right")
plt.show()

#model compare
# Accuracy for both models
acc_lr = accuracy_score(y_test, y_pred1)
acc_svm = accuracy_score(y_test, y_pred2)

# ROC-AUC for both models
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob1)
auc_lr = auc(fpr_lr, tpr_lr)

fpr_svm, tpr_svm, _ = roc_curve(y_test, y_prob2)
auc_svm = auc(fpr_svm, tpr_svm)
comparison_df = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM"],
    "Accuracy": [acc_lr, acc_svm],
    "ROC-AUC": [auc_lr, auc_svm]
})

fig, ax = plt.subplots(figsize=(6, 4))
comparison_df.set_index("Model").plot(kind="bar", ax=ax)
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_title("Model Performance Comparison")
ax.legend(loc="lower right")

plt.show()

#streamlit code  
# 
#  
slt.sidebar.title("🧭 Navigation")
page = slt.sidebar.radio(
    "Go to",
    ["🏠 Dashboard", "🔮 Prediction", "ℹ️ About"]
)
model_choice = slt.sidebar.selectbox(
    "Choose Model",
    ["Logistic Regression", "Support Vector Machine (SVM)"]
)
if model_choice == "Logistic Regression":
    model = model1
    y_pred = y_pred1
    y_prob = y_prob1
else:
    model = model2
    y_pred = y_pred2
    y_prob = y_prob2
accuracy1=accuracy_score(y_test,y_pred)
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
if page == "🏠 Dashboard":
    slt.header("📊 Model Performance")

    slt.markdown("<br>", unsafe_allow_html=True)  # spacing
    slt.markdown("###  Model Accuracy", unsafe_allow_html=True)
    
    # Styled accuracy box
    slt.markdown(
        f"""
        <div style='
            background-color: #e0f7fa;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            color: #006064;
        '>
            {accuracy1*100:.2f}%
        </div>


        """,
        unsafe_allow_html=True
    )
    # Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"]
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    slt.pyplot(fig)
    slt.subheader("📈 ROC Curve")

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC)")
    ax.legend(loc="lower right")

    slt.pyplot(fig)

    # Classification Report
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()

    slt.subheader("📋 Classification Report")
    slt.dataframe(report_df.style.format("{:.2f}"))
    slt.subheader("📊 Model Comparison")

    comparison_df = pd.DataFrame({
    "Model": ["Logistic Regression", "SVM"],
    "Accuracy": [acc_lr, acc_svm],
    "ROC-AUC": [auc_lr, auc_svm]
})

    fig, ax = plt.subplots(figsize=(6, 4))
    comparison_df.set_index("Model").plot(kind="bar", ax=ax)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="lower right")

    slt.pyplot(fig)
elif page == "🔮 Prediction":
    slt.header("🔮 Diabetes Prediction")

    preg = slt.number_input("Pregnancies", 0, 20)
    glu = slt.number_input("Glucose", 0, 200)
    bp = slt.number_input("Blood Pressure", 0, 150)
    skin = slt.number_input("Skin Thickness", 0, 100)
    ins = slt.number_input("Insulin", 0, 900)
    bmi = slt.number_input("BMI", 0.0, 70.0, step=0.1)
    dpf = slt.number_input("Diabetes Pedigree Function", 0.0, 3.0, step=0.01)
    age = slt.number_input("Age", 1, 120)

    if slt.button("🧠 Predict Result"):
        user_input = sc.transform([[preg, glu, bp, skin, ins, bmi, dpf, age]])
        result = model.predict(user_input)

        if result[0] == 1:
            slt.warning(
                "⚠️ Based on the analysis, there may be a possibility of diabetes. "
                "Please consider consulting a healthcare professional."
            )
        else:
            slt.success(
                "✅ Based on the provided data, you may not have diabetes. "
                "However, regular health checkups are recommended."
            )

else:
    slt.header("ℹ️ About This App")

    slt.write("""
    **Diabetes Prediction App**
    
    - Algorithm: Logistic Regression 
    - Data Scaling: StandardScaler
    - Imbalance Handling: SMOTE
    - Evaluation: Accuracy, Confusion Matrix, Classification Report
    - Framework: Streamlit
    
    ⚠️ This app is for educational purposes only.
    """)