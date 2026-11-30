"""Degrau 3, redes neurais (Keras 3).

cnn_recortes(): a CNN da Aula 9 (3 x [Conv 3x3 -> ReLU -> MaxPool 2x2], Flatten ->
Dense 128 -> saída), com duas mudanças: entrada 32 x 32 x 1 (elevação, um canal)
e uma única saída sigmoide ("é cratera?"). Aumento de dados: espelhos e rotações
de 90°, que não mudam uma cratera.

unet(): U-Net pequena (estilo DeepMoon, Silburt et al. 2019) que recebe o DEM
inteiro (256 x 256) e devolve um mapa com a probabilidade de cada pixel estar
sobre a borda de uma cratera. Perda: entropia cruzada + Dice.
"""
import numpy as np


def cnn_recortes(lado=32, aumento="completo", largura=1.0, densa=128, dropout=0.3, lr=1e-3):
    """largura multiplica o nº de filtros da Aula 9 (32, 64, 128) sem mudar a arquitetura.

    aumento: "completo" (espelhos + rotações), "vertical" (só espelho de cima para baixo,
    que preserva a direção leste-oeste do Sol nas fotos) ou "nenhum".
    """
    import keras
    from keras import layers
    if aumento is True:
        aumento = "completo"
    cam = [keras.Input((lado, lado, 1))]
    if aumento == "completo":
        cam += [layers.RandomFlip("horizontal_and_vertical", name="espelho"),
                layers.RandomRotation(0.5, fill_mode="reflect", name="gira")]
    elif aumento == "vertical":
        cam += [layers.RandomFlip("vertical", name="espelho")]
    for k, n in enumerate((32, 64, 128), start=1):
        cam += [layers.Conv2D(max(int(n * largura), 4), 3, padding="same", name=f"conv{k}"),
                layers.ReLU(name=f"relu{k}"),
                layers.MaxPooling2D(2, name=f"pool{k}")]
    cam += [layers.Flatten(name="fila"), layers.Dense(densa, activation="relu", name="densa"),
            layers.Dropout(dropout, name="dropout"), layers.Dense(1, activation="sigmoid", name="saida")]
    m = keras.Sequential(cam, name="cnn_recortes")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
              metrics=[keras.metrics.AUC(name="auc")])
    return m


def unet(lado=256, filtros=(32, 64, 128, 256), lr=3e-4, dropout=0.15):
    import keras
    from keras import layers

    def bloco(x, n, nome):
        x = layers.Conv2D(n, 3, padding="same", activation="relu", name=f"{nome}_a")(x)
        return layers.Conv2D(n, 3, padding="same", activation="relu", name=f"{nome}_b")(x)

    ent = keras.Input((lado, lado, 1))
    x, saltos = ent, []
    for i, n in enumerate(filtros[:-1]):
        x = bloco(x, n, f"desce{i}")
        saltos.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(bloco(x, filtros[-1], "fundo"))
    for i, n in reversed(list(enumerate(filtros[:-1]))):
        x = layers.UpSampling2D(2)(x)
        x = layers.Concatenate()([x, saltos[i]])
        x = bloco(x, n, f"sobe{i}")
    sai = layers.Conv2D(1, 1, activation="sigmoid", name="mapa")(x)
    m = keras.Model(ent, sai, name="unet")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=perda_bce_dice)
    return m


def perda_bce_dice(y, p):
    """Entropia cruzada + (1 - Dice). Os anéis ocupam ~1-3 % dos pixels; só com a
    entropia cruzada a rede passa muito tempo prevendo "tudo zero". O termo de
    Dice mede a sobreposição dos anéis e acelera bastante o aprendizado."""
    import keras
    from keras import ops
    b = ops.mean(keras.losses.binary_crossentropy(y, p))
    inter = ops.sum(y * p)
    dice = (2 * inter + 1.0) / (ops.sum(y) + ops.sum(p) + 1.0)
    return b + (1.0 - dice)


def normalizar_dem(imgs):
    """Imagens uint8 (N, H, W) -> float32 (N, H, W, 1), região válida padronizada, borda = 0."""
    x = imgs.astype(np.float32) / 255.0
    m = imgs > 0
    out = np.zeros_like(x)
    for i in range(len(x)):
        if m[i].any():
            v = x[i][m[i]]
            out[i][m[i]] = (v - v.mean()) / (v.std() + 1e-6)
    return out[..., None]


def extrair_crateras_do_mapa(mapa, rmin=5, rmax=40, limiar_mapa=0.1, limiar_corr=0.3, esp=2):
    """Anéis do mapa da U-Net -> crateras, por correlação com anéis-modelo (como no DeepMoon).

    Devolve array (k, 4) x, y, r, pontuação (= correlação do anel-modelo).
    """
    from skimage.feature import match_template, peak_local_max
    alvo = (mapa >= limiar_mapa).astype(np.float32)
    if alvo.sum() == 0:
        return np.zeros((0, 4))
    achados = []
    for r in range(rmin, rmax + 1):
        n = 2 * (r + esp + 1)
        yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
        modelo = (np.abs(np.hypot(xx, yy) - r) <= esp / 2).astype(np.float32)
        corr = match_template(alvo, modelo, pad_input=True)
        pk = peak_local_max(corr, min_distance=2, threshold_abs=limiar_corr, exclude_border=False)
        for py, px in pk:
            achados.append((px, py, r, corr[py, px]))
    return np.array(achados, float) if achados else np.zeros((0, 4))
