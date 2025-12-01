import pandas as pd
import numpy as np
from xgboost import XGBRegressor

class UpliftModel:
    def __init__(self):
        # Gerçek hayatta burada CausalML kullanılır.
        # Demo için basit bir XGBoost yapısı kuruyoruz.
        self.model = XGBRegressor()

    def predict_mock(self, df):
        # Demo amaçlı sahte skorlar üretir
        np.random.seed(42)
        # Yaş düştükçe uplift artıyor gibi simüle edelim
        scores = (70 - df['Age']) * 0.01 + np.random.normal(0, 0.1, len(df))
        return scores