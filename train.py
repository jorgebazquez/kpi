import yaml
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.collector import BinanceDataCollector, DataValidator
from src.features.technical import FeatureEngineer
from src.features.labeling import MultiSetupLabeler
from src.models.setup_model import SetupAwareModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config():
    with open('config/config.yaml', 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    COPILOTO DE CERTEZA V3                         ║
    ║              Multi-Setup Model for Intraday Trading               ║
    ║         Extreme + Momentum + Pullback + Breakout + Range          ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    config = load_config()
    
    # Crear directorios
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    Path('models').mkdir(parents=True, exist_ok=True)
    
    # 1. Colectar datos
    logger.info("📥 Colectando datos históricos...")
    collector = BinanceDataCollector()
    
    all_data = []
    symbols = config['data']['symbols']
    intervals = config['data']['intervals']
    
    for symbol in symbols:
        for interval in intervals:
            try:
                df = collector.collect_historical_data(
                    symbol, interval, 
                    days=config['data']['lookback_days']
                )
                df['symbol'] = symbol
                df['interval'] = interval
                all_data.append(df)
                logger.info(f"✅ {symbol} {interval}: {len(df)} velas")
            except Exception as e:
                logger.error(f"Error collecting {symbol} {interval}: {e}")
    
    if not all_data:
        logger.error("No se pudieron recolectar datos.")
        return
    
    combined_df = pd.concat(all_data, ignore_index=False)
    
    # Validar datos
    validator = DataValidator()
    validation = validator.validate(combined_df)
    logger.info(f"📊 Validación: {validation}")
    
    # 2. Feature Engineering
    logger.info("\n🔧 Creando features técnicas...")
    feature_engineer = FeatureEngineer(config)
    
    processed_dfs = []
    for symbol in symbols:
        for interval in intervals:
            mask = (combined_df['symbol'] == symbol) & (combined_df['interval'] == interval)
            df_subset = combined_df[mask].copy()
            
            if len(df_subset) > 100:
                try:
                    df_features = feature_engineer.create_all_features(df_subset)
                    processed_dfs.append(df_features)
                    logger.info(f"  ✅ {symbol} {interval}: {len(df_features)} muestras")
                except Exception as e:
                    logger.error(f"Error en {symbol} {interval}: {e}")
    
    if not processed_dfs:
        logger.error("No se pudieron crear features.")
        return
    
    all_features = pd.concat(processed_dfs)
    
    # 3. Labeling Multi-Setup
    logger.info("\n🏷️ Creando labels para todos los setups...")
    labeler = MultiSetupLabeler(config)
    all_features = labeler.create_all_labels(all_features)
    
    # 4. Preparar features para entrenamiento
    exclude_cols = [
        'symbol', 'interval', 'open', 'high', 'low', 'close', 'volume',
        'timestamp', 'label', 'label_long', 'label_short', 'label_type',
        'setup_type', 'setup_confidence'
    ]
    
    numeric_cols = all_features.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    X = all_features[feature_cols].copy()
    y_type = all_features['label_type'].copy()
    setup_type = all_features['setup_type'].copy()
    
    # Limpiar valores
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    
    logger.info(f"\n📊 Features: {len(feature_cols)}")
    logger.info(f"📊 Muestras totales: {len(X)}")
    
    # 5. Entrenar modelo
    logger.info("\n🤖 Entrenando modelo Setup-Aware...")
    model = SetupAwareModel(config)
    results = model.train(X, y_type, setup_type)
    
    # 6. Guardar modelo y features
    model.save('models/setup_aware_model.pkl')
    
    # Guardar feature names
    with open('models/feature_names.txt', 'w', encoding='utf-8') as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")
    
    # Guardar datos procesados
    all_features.to_parquet('data/processed/features_labeled.parquet')
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("="*60)
    print(f"📁 Modelo: models/setup_aware_model.pkl")
    print(f"📁 Features: {len(feature_cols)}")
    print(f"📁 Datos: data/processed/features_labeled.parquet")
    print(f"\n📈 Resultados:")
    print(f"   LONG F1: {results['long_f1']:.4f}")
    print(f"   SHORT F1: {results['short_f1']:.4f}")

if __name__ == "__main__":
    main()