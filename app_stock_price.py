import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt


# Load the trained ARIMA model
model = joblib.load('D:\COMPUTER PROGRAMMING AND CODING\MACHINE LEARNING\LEARNEX\PROJECTS\model.pkl') 
 # Ensure 'model.pkl' is uploaded in your Colab session

df = pd.read_csv('D:\COMPUTER PROGRAMMING AND CODING\MACHINE LEARNING\LEARNEX\PROJECTS\GAIL.csv')


# App Title
st.title("Stock Price Prediction App")

# User Input: Start and End Dates
st.write("Enter the date range (Start Date and End Date) to predict stock prices:")

# Input fields for start and end date
start_date = st.date_input("Start Date")
end_date = st.date_input("End Date")

# Prediction Logic
if st.button("Predict"):
    try:
        # Perform predictions for the specified range
            index_future_dates  = pd.date_range(start=start_date,end=end_date)
            pred=model.predict(start=len(df),end=len(df)+len(index_future_dates)-1,typ='levels').rename('ARIMA Predictions')
            pred.index = index_future_dates
            pred.plot(figsize=(12,5),legend=True)
            st.write(pred)
            fig, ax = plt.subplots()
            ax.plot(pred.index, pred)
            st.pyplot(fig)
    except Exception as e:
        st.error(f"An error occurred: {e}")


