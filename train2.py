#This script runs a Kernel Ridge Regression model training pipeline

# Import libraries – KernelRidge from scikit-learn plus helper functions from misc.py
# Inside train2.py
from sklearn.kernel_ridge import KernelRidge
# Assuming load_data is in data.py for this example
from data import load_data 
from misc import split_data, preprocess_data, train_model, evaluate_model 

if __name__ == "__main__":
    # 1. Data Loading //Load data – using load_data() (presumably from another file like data.py).
    df = load_data()

    # 2. Data Splitting //Split data – into training and test sets with split_data().
    X_train, X_test, y_train, y_test = split_data(df)

    # 3. Data Preprocessing (Scaling) //Preprocess – scale features using preprocess_data()
    X_train_scaled, X_test_scaled = preprocess_data(X_train, X_test)

    # 4. Model Training //Train model – initialize KernelRidge(kernel='rbf', alpha=1.0) and train using train_model().
    # Use a common kernel like 'rbf' for KernelRidge
    kr_model = KernelRidge(kernel='rbf', alpha=1.0) 
    trained_kr_model = train_model(kr_model, X_train_scaled, y_train)

    # 5. Model Evaluation //Evaluate – compute Mean Squared Error on test data with evaluate_model().
    mse = evaluate_model(trained_kr_model, X_test_scaled, y_test)

    # Display result //Output – print the final MSE result for the Kernel Ridge model.
    print(f"Kernel Ridge Regressor - Average MSE on Test Set: {mse:.4f}") # [cite: 25]
