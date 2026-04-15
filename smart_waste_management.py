import pandas as pd
import matplotlib.pyplot as plt
import os

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("waste_data.csv")

print("\n📊 DATA PREVIEW")
print(df.head())

# -------------------------------
# 2. DATA CLEANING
# -------------------------------
print("\n🧹 CLEANING DATA")

# Remove duplicates
df = df.drop_duplicates()

# Handle missing values
df = df.ffill()

# -------------------------------
# 3. BASIC ANALYSIS
# -------------------------------
print("\n📈 BASIC STATISTICS")
print(df.describe())

avg_waste = df['Waste_Level'].mean()
print("\n📊 Average Waste Level:", round(avg_waste, 2))

# -------------------------------
# 4. IDENTIFY HOTSPOTS
# -------------------------------
high_waste = df[df['Waste_Level'] > 75]
low_waste = df[df['Waste_Level'] < 40]

print("\n🚨 HIGH WASTE AREAS:")
print(high_waste[['Area', 'Waste_Level']])

print("\n✅ LOW WASTE AREAS:")
print(low_waste[['Area', 'Waste_Level']])

# -------------------------------
# 5. INSIGHTS GENERATION
# -------------------------------
print("\n🧠 INSIGHTS:")

# Insight 1
high_freq_low_waste = df[(df['Collection_Frequency'] >= 5) & (df['Waste_Level'] < 50)]
if not high_freq_low_waste.empty:
    print("• Areas with higher collection frequency tend to have lower waste levels.")

# Insight 2
low_freq_high_waste = df[(df['Collection_Frequency'] <= 3) & (df['Waste_Level'] > 70)]
if not low_freq_high_waste.empty:
    print("• Areas with low collection frequency show higher waste accumulation.")

# Insight 3
top_area = df.loc[df['Waste_Level'].idxmax()]
print(f"• {top_area['Area']} has the highest waste level.")

# -------------------------------
# 6. SUGGESTIONS SYSTEM
# -------------------------------
def suggest_action(row):
    if row['Waste_Level'] > 75:
        return "Increase collection frequency"
    elif row['Waste_Level'] < 40:
        return "Reduce collection frequency"
    else:
        return "Maintain current schedule"

df['Suggestion'] = df.apply(suggest_action, axis=1)

print("\n💡 SUGGESTIONS:")
print(df[['Area', 'Waste_Level', 'Suggestion']])

# -------------------------------
# 7. VISUALIZATION
# -------------------------------

# Bar Chart - Waste by Area
plt.figure()
plt.bar(df['Area'], df['Waste_Level'])
plt.xticks(rotation=45)
plt.title("Waste Level by Area")
plt.xlabel("Area")
plt.ylabel("Waste Level")
plt.tight_layout()
plt.savefig("waste_by_area.png")
plt.show()

# Scatter Plot - Frequency vs Waste


# Debug: show current folder

# Create figure
plt.figure()

plt.scatter(df['Collection_Frequency'], df['Waste_Level'])

plt.title("Collection Frequency vs Waste Level")
plt.xlabel("Collection Frequency")
plt.ylabel("Waste Level")

plt.tight_layout()

# FORCE SAVE (absolute path)
file_path = os.path.join(os.getcwd(), "frequency_vs_waste.png")
plt.savefig(file_path, dpi=300)


# Close figure (important fix)
plt.close()

# Optional: show again (separate figure)
plt.figure()
plt.scatter(df['Collection_Frequency'], df['Waste_Level'])
plt.show()

# -------------------------------
# 8. TOP POLLUTED AREAS
# -------------------------------
top_polluted = df.sort_values(by='Waste_Level', ascending=False).head(3)

print("\n🔥 TOP 3 POLLUTED AREAS:")
print(top_polluted[['Area', 'Waste_Level']])

# -------------------------------
# 9. SAVE RESULTS
# -------------------------------
df.to_csv("processed_waste_data.csv", index=False)




# -------------------------------
# 10. AI MODEL (NEW PART)
# -------------------------------
from sklearn.linear_model import LinearRegression

print("\n🤖 AI MODEL: Waste Prediction")

# Features
X = df[['Population', 'Collection_Frequency']]

# Target
y = df['Waste_Level']

# Train model
model = LinearRegression()
model.fit(X, y)

print("✅ Model trained successfully!")


# Prediction example


sample = pd.DataFrame({
    'Population': [60000],
    'Collection_Frequency': [3]
})

predicted_waste = model.predict(sample)
print(f"\n📊 Predicted Waste Level: {predicted_waste[0]:.2f}")


from sklearn.metrics import r2_score

y_pred = model.predict(X)
score = r2_score(y, y_pred)

print(f"\n📊 Model Accuracy (R² Score): {score:.2f}")

# -------------------------------
# 12. SIMULATED API + AI PREDICTION
# -------------------------------
import random

print("\n🌐 REAL-TIME (SIMULATED API) PREDICTIONS")

def get_live_data():
    areas = ["Whitefield", "BTM", "Indiranagar", "Yelahanka", "Hebbal"]

    data = []
    for area in areas:
        data.append({
            "Area": area,
            "Population": random.randint(30000, 100000),
            "Collection_Frequency": random.randint(1, 6)
        })

    return data


api_data = get_live_data()

areas = []
predicted_values = []

for item in api_data:
    input_df = pd.DataFrame({
        'Population': [item["Population"]],
        'Collection_Frequency': [item["Collection_Frequency"]]
    })

    prediction = model.predict(input_df)[0]

    # Store for visualization
    areas.append(item["Area"])
    predicted_values.append(prediction)

    # Print output (clean)
    print("\n-----------------------------")
    print(f"📍 Area: {item['Area']}")
    print(f"👥 Population: {item['Population']}")
    print(f"🚛 Collection Frequency: {item['Collection_Frequency']}")
    print(f"📊 Predicted Waste Level: {prediction:.2f}")


# -------------------------------
# 13. VISUALIZE AI PREDICTIONS
# -------------------------------
plt.figure()

plt.bar(areas, predicted_values)

plt.title("Predicted Waste Levels (AI + API)")
plt.xlabel("Area")
plt.ylabel("Predicted Waste Level")

plt.tight_layout()

plt.savefig("ai_predicted_waste.png")
plt.show()

print("\n✅ Project Completed Successfully!")

