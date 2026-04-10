MODEL 3 GUI PACKAGE (100% ENGLISH)

Files included:
- app_model3_gui_en.py
- DATA1_metric_kNm2.csv
- run_model3_gui_en.bat
- requirements.txt
- README_EN.txt

What this GUI does:
1. Predict Total/Floor Cost [USD/m²] from the five input variables:
   - Type
   - Tributary Area [m²]
   - Superimposed Load [kN/m²]
   - Formwork [USD/m²]
   - Concrete [USD/m³]

2. Generate scenarios for a user-specified target cost:
   - Historical nearest
   - Synthetic grid
   - Optional type filter
   - Save results to CSV

Model specification:
- PolynomialFeatures(degree=3, interaction_only=False, include_bias=False)
- LinearRegression()
- train_test_split(test_size=0.3, random_state=967)

How to run:
Option 1:
- Double-click run_model3_gui_en.bat

Option 2:
- Open a terminal in this folder
- Install packages:
  pip install -r requirements.txt
- Run:
  python app_model3_gui_en.py
