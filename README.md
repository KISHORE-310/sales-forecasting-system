# Sales Forecasting Using Data Science

An interactive sales forecasting system built using Data Science, Machine Learning and Time-Series Analysis to predict future sales from historical business data.

## Overview

Sales forecasting helps businesses estimate future demand, manage inventory and make informed business decisions.

This project develops a data-driven sales forecasting system that analyzes historical sales datasets, performs data preprocessing and feature engineering, and applies multiple forecasting algorithms to generate future sales predictions.

The application provides an interactive Streamlit-based interface for dataset handling, model evaluation, forecasting and visualization.

## Key Features

- Upload sales datasets in CSV, Excel and JSON formats.
- Data cleaning and preprocessing.
- Feature engineering to identify time-based sales patterns.
- Multiple forecasting models.
- Model performance evaluation and comparison.
- Future sales prediction.
- Interactive graphical visualizations.
- Forecasting outputs for business analysis.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Time-Series Analysis | Statsmodels |
| Data Visualization | Matplotlib, Seaborn |

## Forecasting Models

The project implements three forecasting algorithms:

**1. Linear Regression**

Used as a baseline model to identify linear relationships between sales and relevant input features.

**2. Random Forest**

An ensemble learning algorithm used to identify complex and non-linear relationships in sales data.

**3. ARIMA**

A statistical time-series forecasting model used to analyze historical sales patterns and generate future predictions.

## Project Workflow

1. Data Collection – Obtaining historical sales datasets.
2. Data Preprocessing – Handling missing values, duplicates and inconsistent data.
3. Feature Engineering – Extracting useful time-based and business-related features.
4. Model Training – Training Linear Regression, Random Forest and ARIMA models.
5. Model Evaluation – Comparing forecasting performance.
6. Forecasting – Generating future sales predictions.
7. Visualization – Displaying sales trends and forecasting results through the Streamlit interface.

## Evaluation Metrics

The forecasting models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted sales.
- **RMSE (Root Mean Square Error):** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how well the model explains variation in the target values.

## Dataset Information

The project documentation references publicly available Kaggle sales datasets, including:

- Walmart Sales Forecasting Dataset
- Retail Sales Dataset
- Store Sales Time-Series Dataset

The datasets contain sales-related attributes such as dates, weekly sales, store identifiers, product categories, promotions, revenue and quantity sold.

*Exact dataset links and the datasets included in the repository should be documented after verification.*

## Application Outputs

The application is designed to provide:

- Processed sales data.
- Model evaluation results.
- Forecasting model comparisons.
- Future sales predictions.
- Graphical sales trends and forecasting visualizations.

## Limitations

- Forecasting performance depends on the quality and availability of historical data.
- Sudden market changes and external business factors may affect prediction accuracy.
- The current project does not include advanced deep-learning forecasting models.
- Real-time database integration and cloud deployment are outside the current implementation scope.

## Future Enhancements

- Integration of advanced forecasting models such as LSTM, GRU and Transformers.
- Real-time sales data integration.
- Advanced interactive analytics dashboards.
- Cloud deployment and scalable data processing.
- Integration of external factors such as holidays, weather and promotional campaigns.
- Customer behaviour and product trend analysis.

## Project Team

**Gokaraju Rangaraju Institute of Engineering and Technology (GRIET)**  
Department of Data Science | Academic Year 2025–2026

| Team Member | Name |
|---|---|
| 1 | G Kishore Reddy |
| 2 | Sai Dhrutik T |
| 3 | D Sriram |

**Project Guide:** Ms. S. Srilatha  
Assistant Professor, Department of Data Science

---

Developed as part of the Student Research Project (SRP).
