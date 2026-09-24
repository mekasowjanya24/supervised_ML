from sklearn.tree import DecisionTreeRegressor, export_text
import pandas as pd

data = pd.read_csv("DECISIONTREE(REGRESSION)DATASET.csv")
df = pd.DataFrame(data)

# ENCODING
assessment_map = {
    "Poor": 0,
    "Average": 1,
    "Good": 2
}

assignment_map = {
    "No": 0,
    "Yes": 1
}

project_map = {
    "No": 0,
    "Yes": 1
}

# Convert text into numbers
df["Assessment"] = df["Assessment"].map(assessment_map)
df["Assignment"] = df["Assignment"].map(assignment_map)
df["Project"] = df["Project"].map(project_map)

# INPUT
x = df[["Assessment", "Assignment", "Project"]]

# OUTPUT
y = df["Result"]

# DECISION TREE REGRESSION
model = DecisionTreeRegressor(
    criterion="squared_error",
    random_state=42
)

model.fit(x, y)

# DISPLAY DECISION TREE
print("DECISION TREE")
print("_" * 50)

tree = export_text(
    model,
    feature_names=[
        "Assessment",
        "Assignment",
        "Project"
    ]
)

print(tree)


# PREDICTION FUNCTION
def predict_result(assessment, assignment, project):

    student = [[
        assessment_map[assessment],
        assignment_map[assignment],
        project_map[project]
    ]]

    prediction = model.predict(student)

    return prediction[0]


# PREDICTIONS

student1 = predict_result(
    "Good",
    "Yes",
    "Yes"
)

student2 = predict_result(
    "Good",
    "No",
    "No"
)

student3 = predict_result(
    "Average",
    "No",
    "No"
)

student4 = predict_result(
    "Poor",
    "Yes",
    "Yes"
)


# DISPLAY PREDICTIONS

print("\nPREDICTIONS")
print("-" * 50)

print("Prediction 1 ->", round(student1, 2), "%")
print("Prediction 2 ->", round(student2, 2), "%")
print("Prediction 3 ->", round(student3, 2), "%")
print("Prediction 4 ->", round(student4, 2), "%")