# 🚢 Titanic Survival Prediction

## 📖 Overview

This project predicts **whether a passenger survived the Titanic disaster** using **Logistic Regression**. The dataset is the classic **Titanic dataset (Kaggle)**. ⚓👥

We preprocess the data, analyze survival patterns, train a model, and build a predictive system for individual passenger survival outcomes. 🔮

---

## 📂 Dataset

* **File**: `train.csv`
* **Rows**: 891
* **Columns**: 12 → After preprocessing: 8

### Key Features

* 🎫 PassengerId
* 🎯 Survived (Target: 0 = No, 1 = Yes)
* 🏷️ Pclass
* 👤 Name
* ⚧ Sex
* 🎂 Age
* 👨‍👩‍👦 SibSp (# of siblings/spouses)
* 👨‍👩‍👧 Parch (# of parents/children)
* 🎟️ Ticket
* 💰 Fare
* 🛏️ Cabin (dropped due to many missing values)
* ⚓ Embarked

---

## ⚙️ Preprocessing Steps

1. ❌ Dropped `Cabin` (too many missing values)
2. 🔢 Filled `Age` with mean values
3. 🛠️ Filled `Embarked` with mode (most common value)
4. 🔄 Encoded categorical features:

   * `Sex`: male → 1, female → 0
   * `Embarked`: S → 0, C → 1, Q → 2
5. ✂️ Removed unnecessary columns (`PassengerId`, `Name`, `Ticket`)

✅ No missing values remain after preprocessing.

---

## 📊 Exploratory Data Analysis

* 📈 Distribution plots: Passenger Class, Gender, Survival
* 👥 Grouped survival analysis by Gender, Class, Embarked port
* 🍰 Pie charts: Passenger Category, Gender, Survival ratios
* 🔗 Jointplot of Age vs Fare by Class

Key Insights:

* Females had **higher survival rates** 💃
* 1st Class passengers had **better survival odds** 🏅
* Most passengers embarked from **Southampton (S)** ⚓

---

## 🧠 Model Training

* Model: **Logistic Regression** (max_iter = 1000)
* Dataset split: **80% Train / 20% Test**

---

## 📈 Model Performance

* ✅ Training Accuracy: **80.9%**
* ✅ Test Accuracy: **78.2%**

The model generalizes well with only slight performance drop.

---

## 🚀 Predictive System Example

```python
input_data = (1, 0, 19.0, 0, 0, 30.0, 0)  # Example passenger features

# Convert to numpy array and reshape
input_data_as_numpy_arr = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_arr.reshape(1,-1)

# Prediction
prediction = model.predict(input_data_reshaped)
if prediction[0] == 1:
    print("The person survived.")
else:
    print("The person couldn't survive.")
```

💡 Example Output:

```
The person survived.
```

---

## 📦 Dependencies

* 🐼 pandas
* 🔢 numpy
* 📊 matplotlib
* 🎨 seaborn
* 🤖 scikit-learn

---

## 📝 Conclusion

* Logistic Regression provides a **simple yet effective model** for Titanic survival prediction 🚢
* Survival is strongly influenced by **gender, class, and embarkation port**
* This workflow can be extended with **ensemble models (Random Forest, XGBoost)** for improved accuracy 📈
