import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

APP_TITLE = "Floor Cost Prediction GUI - Model 3"
DATA_FILE = Path(__file__).with_name("DATA1_metric_kNm2.csv")

FEATURES = [
    "Type",
    "Tributary Area [m²]",
    "Superimposed Load [kN/m²]",
    "Formwork [USD/m²]",
    "Concrete [USD/m³]",
]
TARGET = "Total Cost [USD/m²]"

COLUMN_LABELS = {
    "Type": "Type",
    "Tributary Area [m²]": "Tributary Area [m²]",
    "Superimposed Load [kN/m²]": "Superimposed Load [kN/m²]",
    "Formwork [USD/m²]": "Formwork [USD/m²]",
    "Concrete [USD/m³]": "Concrete [USD/m³]",
    TARGET: "Predicted/Target Cost [USD/m²]",
}


class Model3Predictor:
    def __init__(self, data_path: Path):
        self.data_path = data_path
        self.data = pd.read_csv(data_path)
        self.X = self.data[FEATURES].copy()
        self.y = self.data[TARGET].copy()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.3, random_state=967
        )
        self.poly = PolynomialFeatures(degree=3, interaction_only=False, include_bias=False)
        Xtrain_poly = self.poly.fit_transform(self.X_train)
        Xtest_poly = self.poly.transform(self.X_test)
        self.model = LinearRegression().fit(Xtrain_poly, self.y_train)

        y_pred_train = self.model.predict(Xtrain_poly)
        y_pred_test = self.model.predict(Xtest_poly)
        self.metrics = {
            "R2 train": r2_score(self.y_train, y_pred_train),
            "RMSE train": mean_squared_error(self.y_train, y_pred_train) ** 0.5,
            "MAE train": mean_absolute_error(self.y_train, y_pred_train),
            "R2 test": r2_score(self.y_test, y_pred_test),
            "RMSE test": mean_squared_error(self.y_test, y_pred_test) ** 0.5,
            "MAE test": mean_absolute_error(self.y_test, y_pred_test),
        }
        self.summary = self.X.describe().T
        self.medians = self.X.median(numeric_only=True)
        self.full_pred = self.predict_df(self.X)

    def predict_df(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.poly.transform(df[FEATURES]))

    def predict_one(self, values: dict) -> float:
        row = pd.DataFrame([values], columns=FEATURES)
        return float(self.predict_df(row)[0])

    def nearest_historical_scenarios(self, target_cost: float, n: int = 10, type_filter=None):
        df = self.X.copy()
        df["Predicted Cost [USD/m²]"] = self.full_pred
        df["Target Cost [USD/m²]"] = target_cost
        df["Absolute Error"] = np.abs(df["Predicted Cost [USD/m²]"] - target_cost)
        if type_filter not in (None, "All"):
            df = df[df["Type"].round().astype(int) == int(type_filter)]
        return df.sort_values("Absolute Error").head(n).reset_index(drop=True)

    def synthetic_grid_scenarios(self, target_cost: float, n: int = 10, type_filter=None):
        types = sorted(self.X["Type"].round().astype(int).unique().tolist())
        if type_filter not in (None, "All"):
            types = [int(type_filter)]

        cont_features = FEATURES[1:]
        grids = {}
        for col in cont_features:
            q = self.X[col].quantile([0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90]).to_numpy()
            grids[col] = np.unique(np.round(q, 6))

        rows = []
        for t in types:
            for a in grids[cont_features[0]]:
                for b in grids[cont_features[1]]:
                    for c in grids[cont_features[2]]:
                        for d in grids[cont_features[3]]:
                            rows.append([t, a, b, c, d])

        grid_df = pd.DataFrame(rows, columns=FEATURES)
        grid_df["Predicted Cost [USD/m²]"] = self.predict_df(grid_df)
        grid_df["Target Cost [USD/m²]"] = target_cost
        grid_df["Absolute Error"] = np.abs(grid_df["Predicted Cost [USD/m²]"] - target_cost)
        return grid_df.sort_values("Absolute Error").head(n).reset_index(drop=True)


class App(tk.Tk):
    def __init__(self, predictor: Model3Predictor):
        super().__init__()
        self.predictor = predictor
        self.title(APP_TITLE)
        self.geometry("1320x820")
        self.minsize(1180, 740)

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        self._build_ui()

    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_predict = ttk.Frame(notebook)
        self.tab_scenario = ttk.Frame(notebook)
        self.tab_info = ttk.Frame(notebook)

        notebook.add(self.tab_predict, text="Predict cost")
        notebook.add(self.tab_scenario, text="Generate scenarios by target cost")
        notebook.add(self.tab_info, text="Model and data information")

        self._build_predict_tab()
        self._build_scenario_tab()
        self._build_info_tab()

    def _build_predict_tab(self):
        left = ttk.Frame(self.tab_predict)
        left.pack(side="left", fill="y", padx=12, pady=12)
        right = ttk.Frame(self.tab_predict)
        right.pack(side="left", fill="both", expand=True, padx=12, pady=12)

        ttk.Label(left, text="Enter the five input variables", font=("Times New Roman", 16, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12)
        )

        self.predict_vars = {}
        defaults = self.predictor.medians.to_dict()
        defaults["Type"] = int(round(defaults["Type"]))

        row = 1
        for col in FEATURES:
            ttk.Label(left, text=COLUMN_LABELS[col]).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=6)
            if col == "Type":
                var = tk.StringVar(value=str(defaults[col]))
                cb = ttk.Combobox(left, textvariable=var, values=[str(i) for i in range(1, 7)], width=20, state="readonly")
                cb.grid(row=row, column=1, sticky="ew", pady=6)
            else:
                var = tk.StringVar(value=f"{defaults[col]:.3f}")
                ent = ttk.Entry(left, textvariable=var, width=24)
                ent.grid(row=row, column=1, sticky="ew", pady=6)
            self.predict_vars[col] = var
            row += 1

        btn_frame = ttk.Frame(left)
        btn_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(10, 8))
        ttk.Button(btn_frame, text="Predict", command=self.run_prediction).pack(side="left", padx=(0, 8))
        ttk.Button(btn_frame, text="Reset to median values", command=self.reset_prediction_inputs).pack(side="left")

        row += 1
        self.pred_result_var = tk.StringVar(value="Predicted Cost [USD/m²]: --")
        ttk.Label(left, textvariable=self.pred_result_var, font=("Times New Roman", 16, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(16, 8)
        )

        row += 1
        self.pred_text = tk.Text(left, width=48, height=12, wrap="word")
        self.pred_text.grid(row=row, column=0, columnspan=2, sticky="nsew")
        self.pred_text.insert(
            "1.0",
            "This application uses the exact Model 3 specification:\n"
            "- PolynomialFeatures(degree=3, interaction_only=False, include_bias=False)\n"
            "- LinearRegression()\n"
            "- test_size=0.3, random_state=967\n"
        )
        self.pred_text.config(state="disabled")

        ttk.Label(right, text="Reference data range", font=("Times New Roman", 16, "bold")).pack(anchor="w", pady=(0, 8))
        cols = ("Variable", "Min", "Q25", "Median", "Q75", "Max")
        tree = ttk.Treeview(right, columns=cols, show="headings", height=12)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=150 if c != "Variable" else 240, anchor="center")
        tree.pack(fill="both", expand=True)

        desc = self.predictor.summary
        for col in FEATURES:
            tree.insert("", "end", values=(
                col,
                f"{desc.loc[col, 'min']:.3f}",
                f"{self.predictor.X[col].quantile(0.25):.3f}",
                f"{self.predictor.X[col].median():.3f}",
                f"{self.predictor.X[col].quantile(0.75):.3f}",
                f"{desc.loc[col, 'max']:.3f}",
            ))

    def _build_scenario_tab(self):
        top = ttk.Frame(self.tab_scenario)
        top.pack(fill="x", padx=12, pady=12)
        body = ttk.Frame(self.tab_scenario)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.target_cost_var = tk.StringVar(value=f"{self.predictor.y.median():.3f}")
        self.num_scenarios_var = tk.StringVar(value="10")
        self.method_var = tk.StringVar(value="Historical nearest")
        self.type_filter_var = tk.StringVar(value="All")

        ttk.Label(top, text="Target Cost [USD/m²]").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=6)
        ttk.Entry(top, textvariable=self.target_cost_var, width=16).grid(row=0, column=1, sticky="w", pady=6)

        ttk.Label(top, text="Number of scenarios").grid(row=0, column=2, sticky="w", padx=(18, 6), pady=6)
        ttk.Entry(top, textvariable=self.num_scenarios_var, width=10).grid(row=0, column=3, sticky="w", pady=6)

        ttk.Label(top, text="Method").grid(row=0, column=4, sticky="w", padx=(18, 6), pady=6)
        ttk.Combobox(top, textvariable=self.method_var, width=22, state="readonly",
                     values=["Historical nearest", "Synthetic grid"]).grid(row=0, column=5, sticky="w", pady=6)

        ttk.Label(top, text="Type filter").grid(row=0, column=6, sticky="w", padx=(18, 6), pady=6)
        ttk.Combobox(top, textvariable=self.type_filter_var, width=10, state="readonly",
                     values=["All", "1", "2", "3", "4", "5", "6"]).grid(row=0, column=7, sticky="w", pady=6)

        ttk.Button(top, text="Generate scenarios", command=self.run_scenario_search).grid(row=0, column=8, padx=(18, 0), pady=6)
        ttk.Button(top, text="Save CSV", command=self.save_scenarios_csv).grid(row=0, column=9, padx=(8, 0), pady=6)

        self.scenario_info_var = tk.StringVar(value="No results yet.")
        ttk.Label(top, textvariable=self.scenario_info_var, font=("Times New Roman", 12)).grid(
            row=1, column=0, columnspan=10, sticky="w", pady=(6, 0)
        )

        cols = FEATURES + ["Predicted Cost [USD/m²]", "Target Cost [USD/m²]", "Absolute Error"]
        self.scenario_tree = ttk.Treeview(body, columns=cols, show="headings")
        for c in cols:
            self.scenario_tree.heading(c, text=c)
            width = 140
            if c == "Type":
                width = 70
            elif c in ("Predicted Cost [USD/m²]", "Target Cost [USD/m²]", "Absolute Error"):
                width = 150
            self.scenario_tree.column(c, width=width, anchor="center")
        vsb = ttk.Scrollbar(body, orient="vertical", command=self.scenario_tree.yview)
        hsb = ttk.Scrollbar(body, orient="horizontal", command=self.scenario_tree.xview)
        self.scenario_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.scenario_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        self.latest_scenarios = None

    def _build_info_tab(self):
        frame = ttk.Frame(self.tab_info)
        frame.pack(fill="both", expand=True, padx=12, pady=12)
        text = tk.Text(frame, wrap="word")
        text.pack(fill="both", expand=True)
        m = self.predictor.metrics
        content = (
            f"Dataset: {DATA_FILE.name}\n"
            f"Number of samples: {len(self.predictor.data)}\n\n"
            f"Model settings:\n"
            f"- PolynomialFeatures(degree=3, interaction_only=False, include_bias=False)\n"
            f"- LinearRegression()\n"
            f"- train_test_split(test_size=0.3, random_state=967)\n\n"
            f"Performance:\n"
            f"- R2 train  = {m['R2 train']:.6f}\n"
            f"- RMSE train= {m['RMSE train']:.6f}\n"
            f"- MAE train = {m['MAE train']:.6f}\n"
            f"- R2 test   = {m['R2 test']:.6f}\n"
            f"- RMSE test = {m['RMSE test']:.6f}\n"
            f"- MAE test  = {m['MAE test']:.6f}\n\n"
            f"Input variables:\n"
            f"1. Type\n"
            f"2. Tributary Area [m²]\n"
            f"3. Superimposed Load [kN/m²]\n"
            f"4. Formwork [USD/m²]\n"
            f"5. Concrete [USD/m³]\n\n"
            f"Output variable:\n"
            f"- Total Cost [USD/m²]\n"
        )
        text.insert("1.0", content)
        text.config(state="disabled")

    def reset_prediction_inputs(self):
        defaults = self.predictor.medians.to_dict()
        defaults["Type"] = int(round(defaults["Type"]))
        for col, var in self.predict_vars.items():
            if col == "Type":
                var.set(str(defaults[col]))
            else:
                var.set(f"{defaults[col]:.3f}")
        self.pred_result_var.set("Predicted Cost [USD/m²]: --")

    def _collect_prediction_input(self):
        vals = {}
        for col, var in self.predict_vars.items():
            raw = var.get().strip()
            if not raw:
                raise ValueError(f"Missing value for {col}")
            vals[col] = float(raw)
        vals["Type"] = int(round(vals["Type"]))
        return vals

    def run_prediction(self):
        try:
            vals = self._collect_prediction_input()
            pred = self.predictor.predict_one(vals)
            self.pred_result_var.set(f"Predicted Cost [USD/m²]: {pred:.3f}")
            lines = ["Input values:"]
            for k in FEATURES:
                lines.append(f"- {k}: {vals[k]:.3f}" if k != "Type" else f"- {k}: {int(vals[k])}")
            lines.append("")
            lines.append("Note: this prediction uses the exact fitted Model 3 based on DATA1_metric_kNm2.csv.")
            self.pred_text.config(state="normal")
            self.pred_text.delete("1.0", "end")
            self.pred_text.insert("1.0", "\n".join(lines))
            self.pred_text.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Input error", str(e))

    def run_scenario_search(self):
        try:
            target = float(self.target_cost_var.get().strip())
            n = int(self.num_scenarios_var.get().strip())
            if n <= 0:
                raise ValueError("The number of scenarios must be greater than 0.")
            method = self.method_var.get()
            type_filter = self.type_filter_var.get()
            if method == "Historical nearest":
                df = self.predictor.nearest_historical_scenarios(target, n=n, type_filter=type_filter)
            else:
                df = self.predictor.synthetic_grid_scenarios(target, n=n, type_filter=type_filter)
            self.latest_scenarios = df.copy()

            for item in self.scenario_tree.get_children():
                self.scenario_tree.delete(item)
            for _, row in df.iterrows():
                values = []
                for c in FEATURES:
                    v = row[c]
                    if c == "Type":
                        values.append(int(round(v)))
                    else:
                        values.append(f"{v:.3f}")
                values += [
                    f"{row['Predicted Cost [USD/m²]']:.3f}",
                    f"{row['Target Cost [USD/m²]']:.3f}",
                    f"{row['Absolute Error']:.3f}",
                ]
                self.scenario_tree.insert("", "end", values=values)

            self.scenario_info_var.set(
                f"Generated {len(df)} scenarios | Method: {method} | Target cost = {target:.3f} USD/m²"
            )
        except Exception as e:
            messagebox.showerror("Scenario generation error", str(e))

    def save_scenarios_csv(self):
        if self.latest_scenarios is None or self.latest_scenarios.empty:
            messagebox.showwarning("No data", "Please generate scenarios before saving.")
            return
        path = filedialog.asksaveasfilename(
            title="Save scenarios to CSV",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile="model3_scenarios.csv",
        )
        if path:
            self.latest_scenarios.to_csv(path, index=False)
            messagebox.showinfo("Saved", f"File saved:\n{path}")


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")
    predictor = Model3Predictor(DATA_FILE)
    app = App(predictor)
    app.mainloop()


if __name__ == "__main__":
    main()
