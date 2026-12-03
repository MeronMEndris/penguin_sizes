from pycaret.regression import load_model, predict_model
import streamlit as st
import pandas as pd

model = load_model('br_penguins_size')

def predict(model, input_df):
    predictions_df = predict_model(estimator=model, data=input_df)
    predictions = predictions_df.iloc[0]['prediction_label']
    return predictions


def run():
    from PIL import Image
    image = Image.open('logo.jpeg')
    image_h = Image.open('penguin.jpeg')
    st.image(image)
    add_selectbox = st.sidebar.selectbox("How would you like to predict?", ("One", "Multiple"))

    st.sidebar.info("This app is created to predict penguin size")
    st.sidebar.success("https://www.pycaret.org")

    st.sidebar.image(image_h)
    st.title("Penguin Size Prediction App")

    if add_selectbox == 'One':
        length = st.number_input('Culmen_length_mm', min_value=1, max_value=100, value=25)
        depth = st.number_input('Culmen_depth_mm', min_value=1, max_value=100, value=25)
        flength = st.number_input('Flipper_length_mm', min_value=1, max_value=100, value=25)
        island = st.selectbox('Island', ['Torgersen', 'Biscoe', 'Dream'])
        species = st.selectbox('Species', ['Adelie', 'Chinstrap', 'Gentoo'])
        sex = st.selectbox('Sex', ['male', 'female'])
        output = ""
        input_dict = {'culmen_length_mm': length, 'culmen_depth_mm': depth, 'flipper_length_mm': flength, 'island': island, 'species': species, 'sex': sex}
        input_df = pd.DataFrame([input_dict])
        if st.button("Predit"):
            output = predict(model=model, input_df=input_df)
            output = '$'+str(output)
        st.success("The output is {}".format(output))
    elif add_selectbox == 'Multiple':
        file_upload = st.file_uploader("Upload csv file for predictions" ,type=["csv"])
        if file_upload is not None:
            data = pd.read_csv(file_upload)
            predictions = predict_model(estimator=model, data=data)
            st.write(predictions)
    

if __name__ == '__main__':
    run()