"""
============================================================
CLASSIFICAÇÃO DE COMPORTAMENTO BOVINO - VERSÃO MELHORADA
============================================================
Estratégias aplicadas sobre o código original:

ABORDAGEM 1 - Feature Engineering + MLP:
  - Janelamento temporal de 25 amostras (1 segundo a 25Hz)
  - Extração de ~18 features estatísticas por janela
  - MLP com arquitetura mais robusta

ABORDAGEM 2 - CNN com janelamento (fiel ao artigo):
  - CNN 1D sobre janelas de série temporal
  - 3 camadas conv + pooling + dense
  - Treinamento com GPU (CUDA) se disponível

Requisitos:
  pip install pandas numpy scikit-learn imbalanced-learn scipy tensorflow matplotlib seaborn
============================================================
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# CONFIGURAÇÕES GLOBAIS
# ============================================================
WINDOW_SIZE = 25        # 1 segundo a 25Hz (igual ao artigo)
STEP_SIZE   = 12        # sobreposição de 50% entre janelas
RANDOM_SEED = 42
CLASSES_PRINCIPAIS = ['RES', 'RUS', 'MOV', 'SLT', 'FES']

CSV_FILES = [r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow1.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow2.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow3.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow4.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow5.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow6.csv']

# Configuração de estilo para os gráficos
sns.set_theme(style="whitegrid")

# ============================================================
# FUNÇÕES GRÁFICAS (NOVAS)
# ============================================================
def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
    """Gera e salva um Heatmap da Matriz de Confusão."""
    print(f"  Gerando gráfico: {filename}...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                annot_kws={"size": 12})
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('Comportamento Real', fontsize=12)
    plt.xlabel('Previsão do Modelo', fontsize=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show(block=False) # Exibe sem travar o código
    plt.pause(2) # Pausa para renderizar

def plot_learning_curves_cnn(history, title, filename):
    """Gera e salva o gráfico duplo de Acurácia e Perda (Loss) para a CNN."""
    print(f"  Gerando gráfico: {filename}...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfico de Acurácia
    axes[0].plot(history.history['accuracy'], label='Treino', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validação', linewidth=2, linestyle='--')
    axes[0].set_title(f'Acurácia - {title}', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Acurácia')
    axes[0].set_xlabel('Época (Iteração)')
    axes[0].legend()
    
    # Gráfico de Perda (Loss)
    axes[1].plot(history.history['loss'], label='Treino', color='red', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validação', color='darkred', linewidth=2, linestyle='--')
    axes[1].set_title(f'Perda (Loss) - {title}', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Loss (Erro)')
    axes[1].set_xlabel('Época (Iteração)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show(block=False)
    plt.pause(2)

def plot_mlp_loss(mlp_model, title, filename):
    """Gera e salva o gráfico de Perda (Loss) para o MLP do Scikit-Learn."""
    print(f"  Gerando gráfico: {filename}...")
    plt.figure(figsize=(8, 5))
    plt.plot(mlp_model.loss_curve_, color='blue', linewidth=2)
    plt.title(f'Curva de Aprendizado (Loss) - {title}', fontsize=14, fontweight='bold')
    plt.xlabel('Iterações (Épocas)')
    plt.ylabel('Erro (Loss)')
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show(block=False)
    plt.pause(2)


# ============================================================
# FASE 1: CARREGAMENTO E PRÉ-PROCESSAMENTO
# ============================================================
def carregar_dados(arquivos):
    print("=" * 60)
    print("FASE 1: CARREGAMENTO DOS DADOS")
    print("=" * 60)
    frames = []
    for f in arquivos:
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
            print(f"  [OK] {f} carregado")
        else:
            print(f"  [AVISO] {f} não encontrado, pulando...")
    if not frames:
        raise FileNotFoundError("Nenhum arquivo CSV encontrado no diretório atual.")
    df = pd.concat(frames, ignore_index=True)
    print(f"\n  Total de amostras brutas: {len(df):,}")
    df = df.dropna(subset=['Label']).copy()
    df['Label'] = df['Label'].apply(lambda x: x if x in CLASSES_PRINCIPAIS else 'ETC')
    print(f"  Após limpeza e agrupamento: {len(df):,}")
    print(f"  Distribuição:\n{df['Label'].value_counts().to_string()}")
    return df

# ============================================================
# FASE 2: JANELAMENTO TEMPORAL
# ============================================================
def criar_janelas(df, window_size=WINDOW_SIZE, step=STEP_SIZE):
    print("\n" + "=" * 60)
    print("FASE 2: JANELAMENTO TEMPORAL")
    print("=" * 60)
    print(f"  Tamanho da janela: {window_size} amostras ({window_size/25:.1f}s a 25Hz)")
    print(f"  Passo (step):      {step} amostras (sobreposição de {100*(1-step/window_size):.0f}%)")

    X_vals = df[['AccX', 'AccY', 'AccZ']].values
    y_vals = df['Label'].values

    janelas_X = []
    janelas_y = []

    for i in range(0, len(X_vals) - window_size, step):
        janela = X_vals[i:i + window_size]
        labels_janela = y_vals[i:i + window_size]

        # CORREÇÃO: Usando numpy para contar textos (strings) em vez do scipy
        valores_unicos, contagens = np.unique(labels_janela, return_counts=True)
        indice_maior = np.argmax(contagens)
        label_mais_comum = valores_unicos[indice_maior]
        maior_contagem = contagens[indice_maior]

        if maior_contagem / window_size >= 0.80:
            janelas_X.append(janela)
            janelas_y.append(label_mais_comum)

    janelas_X = np.array(janelas_X)
    janelas_y = np.array(janelas_y)

    print(f"  Janelas criadas: {len(janelas_X):,}")
    uniq, cnt = np.unique(janelas_y, return_counts=True)
    for u, c in zip(uniq, cnt):
        print(f"    {u}: {c:,}")
    return janelas_X, janelas_y

# ============================================================
# FASE 3: EXTRAÇÃO DE FEATURES (para MLP com features)
# ============================================================
def extrair_features(janelas_X):
    print("\n" + "=" * 60)
    print("FASE 3: EXTRAÇÃO DE FEATURES ESTATÍSTICAS")
    print("=" * 60)

    features_list = []
    for janela in janelas_X:
        feats = []
        mag = np.sqrt(np.sum(janela ** 2, axis=1))

        for eixo_idx in range(3):
            col = janela[:, eixo_idx]
            feats.extend([
                np.mean(col),
                np.std(col),
                np.min(col),
                np.max(col),
                np.max(col) - np.min(col),
                np.sum(col ** 2) / len(col),
            ])

        feats.extend([
            np.mean(mag),
            np.std(mag),
            np.max(mag) - np.min(mag),
        ])

        features_list.append(feats)

    features = np.array(features_list)
    print(f"  Shape das features: {features.shape}  ({features.shape[1]} features por janela)")
    return features


# ============================================================
# FASE 4: DIVISÃO, SMOTE E NORMALIZAÇÃO
# ============================================================
def preparar_dados(X, y, usar_smote=True, flatten=True):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    if flatten and X.ndim == 3:
        X_flat = X.reshape(len(X), -1)
    else:
        X_flat = X

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_flat, y_enc, test_size=0.10, random_state=RANDOM_SEED, stratify=y_enc)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1111, random_state=RANDOM_SEED, stratify=y_temp)

    if usar_smote and flatten:
        print("  Aplicando SMOTE no conjunto de treino...")
        smote = SMOTE(random_state=RANDOM_SEED)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"  Amostras após SMOTE: {len(X_train):,}")

    scaler = StandardScaler()
    if flatten:
        X_train = scaler.fit_transform(X_train)
        X_val   = scaler.transform(X_val)
        X_test  = scaler.transform(X_test)
    else:
        orig_shape = X_train.shape
        X_train_2d = X_train.reshape(-1, X_train.shape[-1])
        scaler.fit(X_train_2d)
        X_train = scaler.transform(X_train.reshape(-1, X_train.shape[-1])).reshape(orig_shape)
        X_val   = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
        X_test  = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test, le


def imprimir_resultados(nome, y_test, y_pred, le):
    print(f"\n{'='*60}")
    print(f"RESULTADOS — {nome}")
    print(f"{'='*60}")
    acc = accuracy_score(y_test, y_pred)
    print(f"  Acurácia Geral: {acc*100:.2f}%\n")
    print(classification_report(y_test, y_pred,
                                target_names=le.classes_,
                                digits=4))
    return acc


# ============================================================
# ABORDAGEM 1: MLP COM FEATURES ESTATÍSTICAS
# ============================================================
def treinar_mlp_features(janelas_X, janelas_y):
    print("\n" + "=" * 60)
    print("ABORDAGEM 1: MLP COM FEATURES ESTATÍSTICAS")
    print("=" * 60)

    features = extrair_features(janelas_X)

    X_train, X_val, X_test, y_train, y_val, y_test, le = preparar_dados(
        features, janelas_y, usar_smote=True, flatten=True)

    print("\n  Treinando MLP...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_SEED,
        verbose=False
    )
    mlp.fit(X_train, y_train)

    y_pred = mlp.predict(X_test)
    acc = imprimir_resultados("MLP + FEATURES ESTATÍSTICAS", y_test, y_pred, le)
    
    # Chamando as novas funções gráficas
    plot_mlp_loss(mlp, "MLP (Features Estatísticas)", "grafico_loss_mlp.png")
    plot_confusion_matrix(y_test, y_pred, le.classes_, "Matriz de Confusão - MLP", "matriz_confusao_mlp.png")
    
    return acc


# ============================================================
# ABORDAGEM 2: CNN COM JANELAMENTO TEMPORAL (TensorFlow/Keras)
# ============================================================
def treinar_cnn_temporal(janelas_X, janelas_y):
    print("\n" + "=" * 60)
    print("ABORDAGEM 2: CNN 1D COM JANELAMENTO TEMPORAL")
    print("=" * 60)

    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import (Conv1D, MaxPooling1D, Flatten,
                                              Dense, Dropout, BatchNormalization)
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.utils import to_categorical

        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  [GPU] Usando: {gpus[0].name}")
        else:
            print("  [CPU] GPU não detectada, usando CPU")

    except ImportError:
        print("  [ERRO] TensorFlow não instalado.")
        print("  Execute: pip install tensorflow")
        print("  Pulando CNN...")
        return None

    X_train, X_val, X_test, y_train, y_val, y_test, le = preparar_dados(
        janelas_X, janelas_y, usar_smote=False, flatten=False)

    n_classes = len(le.classes_)

    y_train_oh = to_categorical(y_train, n_classes)
    y_val_oh   = to_categorical(y_val,   n_classes)

    model = Sequential([
        Conv1D(32, kernel_size=9, activation='relu', padding='same', input_shape=(WINDOW_SIZE, 3)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(64, kernel_size=5, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(96, kernel_size=3, activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(n_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    callbacks = [
        EarlyStopping(patience=15, restore_best_weights=True, monitor='val_accuracy'),
        ReduceLROnPlateau(factor=0.5, patience=7, monitor='val_loss', verbose=1)
    ]

    print("\n  Treinando CNN...")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, to_categorical(y_val, n_classes)),
        epochs=100,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    acc = imprimir_resultados("CNN 1D TEMPORAL", y_test, y_pred, le)

    # Chamando as novas funções gráficas
    plot_learning_curves_cnn(history, "CNN 1D", "grafico_curvas_cnn.png")
    plot_confusion_matrix(y_test, y_pred, le.classes_, "Matriz de Confusão - CNN", "matriz_confusao_cnn.png")

    model.save("cnn_comportamento_bovino.keras")
    print("  Modelo salvo em: cnn_comportamento_bovino.keras")

    return acc


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  CLASSIFICAÇÃO DE COMPORTAMENTO BOVINO - v2.0")
    print("  Comparação: MLP+Features vs CNN Temporal")
    print("=" * 60)

    df = carregar_dados(CSV_FILES)

    janelas_X, janelas_y = criar_janelas(df)

    resultados = {}

    print("\n\n>>> INICIANDO ABORDAGEM 1 <<<")
    acc_mlp = treinar_mlp_features(janelas_X, janelas_y)
    resultados['MLP + Features'] = acc_mlp

    print("\n\n>>> INICIANDO ABORDAGEM 2 <<<")
    acc_cnn = treinar_cnn_temporal(janelas_X, janelas_y)
    if acc_cnn:
        resultados['CNN 1D Temporal'] = acc_cnn

    print("\n" + "=" * 60)
    print("RESUMO COMPARATIVO")
    print("=" * 60)
    print(f"  {'Modelo':<25} {'Acurácia':>10}")
    print(f"  {'-'*35}")
    print(f"  {'Original (MLP bruto)':<25} {'44.00%':>10}  ← baseline anterior")
    for nome, acc in resultados.items():
        print(f"  {nome:<25} {acc*100:>9.2f}%")
    print(f"\n  Artigo de referência (CNN): {'99.65%':>10}")
    print("=" * 60)
    
    # Comando final para garantir que as janelas gráficas fiquem abertas no final da execução
    plt.show()