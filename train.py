#This script runs a Decision Tree regression model training pipeline

# Import libraries – DecisionTreeRegressor from scikit-learn plus helper functions from misc.py
# Inside train.py 
from sklearn.tree import DecisionTreeRegressor
# Import from the file containing load_data (e.g., data.py or misc.py)
# Assuming load_data is in data.py for this example
from data import load_data 
from misc import split_data, preprocess_data, train_model, evaluate_model

if __name__ == "__main__":
    # 1. Data Loading //Load data – using load_data()
    df = load_data()

    # 2. Data Splitting //Split data – into training and test sets with split_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # 3. Data Preprocessing (Scaling) //Preprocess – scale or normalize features with preprocess_data()
    X_train_scaled, X_test_scaled = preprocess_data(X_train, X_test)

    # 4. Model Training //Train model – initialize DecisionTreeRegressor(random_state=42) and train using train_model().
    dt_model = DecisionTreeRegressor(random_state=42)
    trained_dt_model = train_model(dt_model, X_train_scaled, y_train)

    # 5. Model Evaluation //Evaluate – compute Mean Squared Error on test data with evaluate_model().
    mse = evaluate_model(trained_dt_model, X_test_scaled, y_test)

    # Display result //Output – print the final MSE result for the Decision Tree model.
    print(f"Decision Tree Regressor - Average MSE on Test Set: {mse:.4f}")
