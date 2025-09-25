import streamlit as st
import pandas as pd
import pickle
import json

st.set_page_config(
    page_title="Alcohol Sales Predictor",
    page_icon="✌️",
    layout="wide"
)

@st.cache_resource
def load_model():
    with open('alcohol_sales_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts

artifacts = load_model()
model = artifacts['model']
preprocessor = artifacts['preprocessor']

with open('model_metadata.json') as f:
    metadata = json.load(f)

st.title("Alcohol Sales Prediction Dashboard")
st.markdown("""
Predict total sales based on product and store characteristics using our machine learning model.
""")

tab1, tab2, tab3 = st.tabs(["Predict", "Model Info", "Sample Data"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Product Details")
        alcohol_type = st.selectbox(
            "Alcohol Type",
            options=['Beer', 'Wine', 'Vodka', 'Whiskey', 'Rum', 'Brandy', 'Liqueur']
        )
        bottle_volume = st.number_input(
            "Bottle Volume (ml)",
            min_value=50,
            max_value=2000,
            value=750,
            step=50
        )
        pack_size = st.number_input(
            "Pack Size",
            min_value=1,
            max_value=24,
            value=1,
            step=1
        )
    
    with col2:
        st.subheader("Store Details")
        gender = st.radio(
            "Customer Gender",
            options=['Male', 'Female'],
            horizontal=True
        )
        store_type = st.selectbox(
            "Store Type",
            options=['Supermarket', 'Wine Shop', 'Liquor Store']
        )
    
    if st.button("Predict Sales", type="primary"):

        input_data = pd.DataFrame({
            'Gender': [gender],
            'Alcohol_Type': [alcohol_type],
            'Store_Type': [store_type],
            'Bottle_Volume_ml': [bottle_volume],
            'Pack_Size': [pack_size]
        })
        

        X_new = preprocessor.transform(input_data)
        prediction = model.predict(X_new)[0]
        

        st.success(f"Predicted Total Sales: **${prediction:,.2f}**")
        

        with st.expander("How this prediction was calculated"):
            st.markdown(f"""
            - **Alcohol Type**: {alcohol_type}
            - **Bottle Volume**: {bottle_volume} ml
            - **Pack Size**: {pack_size}
            - **Customer Gender**: {gender}
            - **Store Type**: {store_type}
            
            The model analyzed similar historical sales patterns to make this prediction.
            """)

with tab2:
    st.subheader("Model Information")
    
    st.metric("Mean Absolute Error (MAE)", f"${metadata['performance']['MAE']:,.2f}")
    st.metric("Root Mean Squared Error (RMSE)", f"${metadata['performance']['RMSE']:,.2f}")
    st.metric("R-squared (R²)", f"{metadata['performance']['R2']:.3f}")
    
    st.subheader("Model Features")
    st.write("**Categorical Features:**")
    st.write(metadata['features']['categorical'])
    
    st.write("**Numeric Features:**")
    st.write(metadata['features']['numeric'])
    
    st.write(f"**Algorithm:** {metadata['model_type']}")
    st.write(f"**Version:** {metadata['version']}")

with tab3:
    st.subheader("Sample Training Data Patterns")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Highest Selling Type", "Whiskey", "Premium spirits")
    
    with col2:
        st.metric("Most Common Store", "Supermarket", "60% of sales")
    
    with col3:
        st.metric("Avg Bottle Size", "500ml", "Range: 330ml-1000ml")
    
    sample_data = pd.DataFrame({
        "Alcohol Type": ["Beer", "Wine", "Whiskey"],
        "Bottle Size": [330, 750, 500],
        "Avg Price": [9.0, 15.0, 65.0],
        "Typical Sales": [27.0, 60.0, 1235.0]
    })
    st.dataframe(sample_data, hide_index=True)

