"""Educational Student Performance Analysis using a Decision Tree.
The included CSV is synthetic demo data, not real student records.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

FEATURES = ["Attendance", "StudyHours", "InternalMarks",
            "Assignments", "Participation", "PreviousScore"]

def main():
    data = pd.read_csv("student_performance.csv")
    X, y = data[FEATURES], data["Performance"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"Demo test accuracy: {accuracy_score(y_test, predicted)*100:.2f}%")
    print(classification_report(y_test, predicted, zero_division=0))

    print("\\nEnter student details:")
    values = [
        float(input("Attendance (0-100): ")),
        float(input("Study hours per day (0-24): ")),
        float(input("Internal marks (0-50): ")),
        float(input("Assignments completed (0-10): ")),
        float(input("Participation (1-10): ")),
        float(input("Previous score (0-100): "))
    ]
    limits = [(0,100),(0,24),(0,50),(0,10),(1,10),(0,100)]
    if any(not lo <= v <= hi for v,(lo,hi) in zip(values,limits)):
        print("Please check the allowed input ranges and run again.")
        return
    student = pd.DataFrame([values], columns=FEATURES)
    print("Predicted performance:", model.predict(student)[0])
    print("Note: Educational demo using synthetic data; not for real academic decisions.")

if __name__ == "__main__":
    main()
