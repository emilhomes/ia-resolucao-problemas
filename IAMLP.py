import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import (train_test_split, LeaveOneGroupOut,
                                      GroupKFold, GridSearchCV)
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
STEP_SIZE   = 12        # sobreposição de ~50% entre janelas (ok agora: o
                         # split é por vaca, então janelas sobrepostas da
                         # mesma vaca nunca ficam espalhadas entre
                         # treino e teste de folds diferentes)
RANDOM_SEED = 42
CLASSES_PRINCIPAIS = ['RES', 'RUS', 'MOV', 'SLT', 'FES']

CSV_FILES = [r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow1.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow2.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow3.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow4.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow5.csv', r'C:\Users\Eduardo Milhomes\Downloads\JapaneseBlackBeefData\cow6.csv']

# Deixe True se quiser rodar uma busca de hiperparâmetros (mais lento)
EXECUTAR_GRID_SEARCH = False

sns.set_theme(style="whitegrid")

# ============================================================
# FUNÇÕES GRÁFICAS
# ============================================================
def plot_confusion_matrix(y_true, y_pred, classes, title, filename):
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
    plt.show(block=False)
    plt.pause(2)

def plot_mlp_loss(mlp_model, title, filename):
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
            d = pd.read_csv(f)
            d['cow_id'] = os.path.splitext(os.path.basename(f))[0]  # ex: 'cow1'
            frames.append(d)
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
# FASE 2: JANELAMENTO TEMPORAL (agora feito POR VACA, sem cruzar)
# ============================================================
def criar_janelas(df, window_size=WINDOW_SIZE, step=STEP_SIZE):
    print("\n" + "=" * 60)
    print("FASE 2: JANELAMENTO TEMPORAL (por vaca)")
    print("=" * 60)
    print(f"  Tamanho da janela: {window_size} amostras ({window_size/25:.1f}s a 25Hz)")
    print(f"  Passo (step):      {step} amostras (sobreposição de {100*(1-step/window_size):.0f}%)")

    janelas_X, janelas_y, janelas_grupo = [], [], []

    for cow_id, grupo in df.groupby('cow_id', sort=False):
        X_vals = grupo[['AccX', 'AccY', 'AccZ']].values
        y_vals = grupo['Label'].values

        for i in range(0, len(X_vals) - window_size, step):
            janela = X_vals[i:i + window_size]
            labels_janela = y_vals[i:i + window_size]

            valores_unicos, contagens = np.unique(labels_janela, return_counts=True)
            indice_maior = np.argmax(contagens)
            label_mais_comum = valores_unicos[indice_maior]
            maior_contagem = contagens[indice_maior]

            if maior_contagem / window_size >= 0.80:
                janelas_X.append(janela)
                janelas_y.append(label_mais_comum)
                janelas_grupo.append(cow_id)

    janelas_X = np.array(janelas_X)
    janelas_y = np.array(janelas_y)
    janelas_grupo = np.array(janelas_grupo)

    print(f"  Janelas criadas: {len(janelas_X):,} (vindas de {df['cow_id'].nunique()} vacas)")
    uniq, cnt = np.unique(janelas_y, return_counts=True)
    for u, c in zip(uniq, cnt):
        print(f"    {u}: {c:,}")
    return janelas_X, janelas_y, janelas_grupo

# ============================================================
# FASE 3: EXTRAÇÃO DE FEATURES (ampliada)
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
                np.sum(col ** 2) / len(col),     # energia
                stats.skew(col),                 # assimetria
                stats.kurtosis(col),              # curtose
            ])

        feats.extend([
            np.mean(mag),
            np.std(mag),
            np.max(mag) - np.min(mag),
            stats.skew(mag),
            stats.kurtosis(mag),
            np.mean(np.abs(janela[:, 0]) + np.abs(janela[:, 1]) + np.abs(janela[:, 2])),  # SMA
        ])

        # correlação entre eixos (captura padrão de movimento conjunto)
        corr_xy = np.corrcoef(janela[:, 0], janela[:, 1])[0, 1]
        corr_xz = np.corrcoef(janela[:, 0], janela[:, 2])[0, 1]
        corr_yz = np.corrcoef(janela[:, 1], janela[:, 2])[0, 1]
        feats.extend([corr_xy, corr_xz, corr_yz])

        # se algum eixo for constante na janela, corrcoef/skew podem dar NaN
        feats = np.nan_to_num(feats, nan=0.0).tolist()
        features_list.append(feats)

    features = np.array(features_list)
    print(f"  Shape das features: {features.shape}  ({features.shape[1]} features por janela)")
    return features


def imprimir_resultados(nome, y_test, y_pred, le):
    print(f"\n{'='*60}")
    print(f"RESULTADOS — {nome}")
    print(f"{'='*60}")
    acc = accuracy_score(y_test, y_pred)
    print(f"  Acurácia: {acc*100:.2f}%\n")
    print(classification_report(y_test, y_pred,
                                target_names=le.classes_,
                                digits=4))
    return acc


# ============================================================
# ABORDAGEM: MLP avaliado com LEAVE-ONE-COW-OUT (sem vazamento)
# ============================================================
def avaliar_mlp_logo(features, janelas_y, janelas_grupo):
    print("\n" + "=" * 60)
    print("VALIDAÇÃO: LEAVE-ONE-COW-OUT")
    print("=" * 60)
    print("  Cada rodada treina com todas as vacas menos uma, e testa")
    print("  exatamente na vaca de fora (que o modelo nunca viu).")

    le = LabelEncoder()
    y_enc = le.fit_transform(janelas_y)

    logo = LeaveOneGroupOut()
    accs = []
    y_true_all, y_pred_all = [], []
    ultimo_mlp = None  # guardamos o último treinado só pra plotar a loss de exemplo

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(features, y_enc, janelas_grupo), start=1):
        vaca_fora = np.unique(janelas_grupo[test_idx])[0]

        X_train, X_test = features[train_idx], features[test_idx]
        y_train, y_test = y_enc[train_idx], y_enc[test_idx]

        # SMOTE só no treino; se falhar (classe com poucas amostras), segue sem ele
        try:
            smote = SMOTE(random_state=RANDOM_SEED)
            X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
        except ValueError as e:
            print(f"  [AVISO] SMOTE falhou no fold '{vaca_fora}' ({e}); seguindo sem balanceamento.")
            X_train_bal, y_train_bal = X_train, y_train

        scaler = StandardScaler()
        X_train_bal = scaler.fit_transform(X_train_bal)
        X_test_s = scaler.transform(X_test)

        mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            alpha=1e-3,            # regularização L2 (ajuda a generalizar)
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=RANDOM_SEED,
        )
        mlp.fit(X_train_bal, y_train_bal)
        y_pred = mlp.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        accs.append(acc)
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        ultimo_mlp = mlp

        print(f"  Fold {fold_i} (vaca de teste: {vaca_fora}): acurácia = {acc*100:.2f}%")

    accs = np.array(accs)
    print(f"\n  Acurácia média (Leave-One-Cow-Out): {accs.mean()*100:.2f}% (+/- {accs.std()*100:.2f}%)")

    print("\n  Relatório agregado (predições de todas as vacas como teste, uma vez cada):")
    print(classification_report(y_true_all, y_pred_all, target_names=le.classes_, digits=4))

    plot_confusion_matrix(y_true_all, y_pred_all, le.classes_,
                           "Matriz de Confusão - MLP (Leave-One-Cow-Out)",
                           "matriz_confusao_mlp_logo.png")
    if ultimo_mlp is not None:
        plot_mlp_loss(ultimo_mlp, "MLP (último fold)", "grafico_loss_mlp_ultimo_fold.png")

    return accs, le


# ============================================================
# (OPCIONAL) BUSCA DE HIPERPARÂMETROS SEM VAZAR VACA ENTRE FOLDS
# ============================================================
def grid_search_mlp(features, janelas_y, janelas_grupo):
    print("\n" + "=" * 60)
    print("BUSCA DE HIPERPARÂMETROS (GroupKFold, sem vazamento)")
    print("=" * 60)

    le = LabelEncoder()
    y_enc = le.fit_transform(janelas_y)

    n_grupos = len(np.unique(janelas_grupo))
    n_splits = max(2, min(5, n_grupos - 1))
    gkf = GroupKFold(n_splits=n_splits)

    # OBS: escalamos antes da busca só para simplificar o GridSearchCV;
    # isso é aceitável aqui porque é só exploração de parâmetros, não é
    # o número final reportado (esse vem do avaliar_mlp_logo).
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    param_grid = {
        'hidden_layer_sizes': [(64, 32), (128, 64), (128, 64, 32)],
        'alpha': [1e-4, 1e-3, 1e-2],
    }

    base_mlp = MLPClassifier(max_iter=300, early_stopping=True, random_state=RANDOM_SEED)

    try:
        grid = GridSearchCV(
            base_mlp, param_grid,
            cv=list(gkf.split(features_scaled, y_enc, janelas_grupo)),
            scoring='accuracy', n_jobs=-1
        )
        grid.fit(features_scaled, y_enc)
        print(f"  Melhores parâmetros: {grid.best_params_}")
        print(f"  Melhor acurácia média (CV): {grid.best_score_*100:.2f}%")
        return grid.best_params_
    except Exception as e:
        print(f"  [AVISO] Busca de hiperparâmetros falhou ({e}); usando parâmetros padrão.")
        return None


# ============================================================
# MODELO FINAL (treinado com TODOS os dados, para uso/deploy)
# ============================================================
def treinar_modelo_final(features, janelas_y, melhores_params=None):
    print("\n" + "=" * 60)
    print("MODELO FINAL (treinado com todos os dados disponíveis)")
    print("=" * 60)
    print("  Atenção: a acurácia mostrada aqui usa um split aleatório por")
    print("  AMOSTRA (não por vaca) só pra checagem rápida do treino final.")
    print("  O número confiável de desempenho real é o do Leave-One-Cow-Out.")

    le = LabelEncoder()
    y_enc = le.fit_transform(janelas_y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        features, y_enc, test_size=0.2, random_state=RANDOM_SEED, stratify=y_enc)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED, stratify=y_temp)

    try:
        smote = SMOTE(random_state=RANDOM_SEED)
        X_train, y_train = smote.fit_resample(X_train, y_train)
    except ValueError as e:
        print(f"  [AVISO] SMOTE falhou ({e}); seguindo sem balanceamento.")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    params = melhores_params or {}
    mlp = MLPClassifier(
        hidden_layer_sizes=params.get('hidden_layer_sizes', (128, 64)),
        activation='relu',
        solver='adam',
        alpha=params.get('alpha', 1e-3),
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_SEED,
        verbose=False
    )
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)

    imprimir_resultados("MLP - Modelo Final", y_test, y_pred, le)
    plot_mlp_loss(mlp, "MLP - Modelo Final", "grafico_loss_mlp_final.png")
    plot_confusion_matrix(y_test, y_pred, le.classes_,
                           "Matriz de Confusão - Modelo Final",
                           "matriz_confusao_mlp_final.png")

    joblib.dump(mlp, "mlp_comportamento_bovino.pkl")
    joblib.dump(scaler, "scaler_comportamento_bovino.pkl")
    joblib.dump(le, "label_encoder_comportamento_bovino.pkl")
    print("\n  Arquivos salvos: mlp_comportamento_bovino.pkl, "
          "scaler_comportamento_bovino.pkl, label_encoder_comportamento_bovino.pkl")

    return mlp, scaler, le


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  CLASSIFICAÇÃO DE COMPORTAMENTO BOVINO - MLP (v3.0)")
    print("  Janelamento por vaca + validação Leave-One-Cow-Out")
    print("=" * 60)

    df = carregar_dados(CSV_FILES)
    janelas_X, janelas_y, janelas_grupo = criar_janelas(df)
    features = extrair_features(janelas_X)

    accs, le = avaliar_mlp_logo(features, janelas_y, janelas_grupo)

    melhores_params = None
    if EXECUTAR_GRID_SEARCH:
        melhores_params = grid_search_mlp(features, janelas_y, janelas_grupo)

    treinar_modelo_final(features, janelas_y, melhores_params)

    print("\n" + "=" * 60)
    print("RESUMO FINAL")
    print("=" * 60)
    print(f"  Acurácia média honesta (Leave-One-Cow-Out): "
          f"{accs.mean()*100:.2f}% (+/- {accs.std()*100:.2f}%)")
    print("  -> Esse é o número que reflete o desempenho esperado em vacas novas.")
    print("=" * 60)

    plt.show()
