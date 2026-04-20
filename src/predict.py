import pickle

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

area = 2000
bedrooms = 3
bathrooms = 2

prediction = model.predict([[area, bedrooms, bathrooms]])

print(f"Predicted Price: {prediction[0]}")
