"""KNN: clasificacion de 10000 eventos de MAGIC Gamma Telescope."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sin-ventana', action='store_true', help='Guardar el resultado sin abrir ventanas.')
    
    args = parser.parse_args()
    import matplotlib
    if args.sin_ventana:
        matplotlib.use('Agg')

    import time
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
        ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score)
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    SEMILLA = 42
    VARIABLES = ['fLength', 'fWidth', 'fSize', 'fConc', 'fConc1',
                 'fAsym', 'fM3Long', 'fM3Trans', 'fAlpha', 'fDist']
    NOMBRES = ['Hadrón (fondo)', 'Gamma (señal)']

    base = Path(__file__).resolve().parent
    archivos = list(base.rglob('*.csv'))
    if len(archivos) != 1:
        raise SystemExit('Debe existir exactamente un CSV dentro de esta actividad.')
    archivo = archivos[0]
    registros = np.genfromtxt(archivo, delimiter=',', names=True, dtype=None, encoding='utf-8-sig')
    if registros.dtype.names != tuple(VARIABLES + ['clase']):
        raise ValueError('Las columnas del CSV no corresponden al dataset.')
    X = np.column_stack([registros[v] for v in VARIABLES]).astype(float)
    clases = registros['clase']
    if set(clases) != {'g', 'h'}:
        raise ValueError('Las clases deben ser g (gamma) y h (hadron).')
    y = (clases == 'g').astype(int)
    if X.shape != (10000, 10) or not np.isfinite(X).all():
        raise ValueError('Se requieren 10000 registros completos y 10 variables.')
    if len(np.unique(X, axis=0)) != 10000:
        raise ValueError('El CSV tiene registros duplicados.')
    print('Dataset:', archivo.name)
    print('Registros:', len(X))
    for clase, cantidad in zip(*np.unique(y, return_counts=True)):
        print(f'{NOMBRES[clase]}: {cantidad}')


    train_ids, test_ids = train_test_split(np.arange(len(X)), test_size=0.2,
        random_state=SEMILLA, stratify=y)
    X_train, X_test = X[train_ids], X[test_ids]
    y_train, y_test = y[train_ids], y[test_ids]
    assert set(train_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(test_ids) == 10000
    print('Entrenamiento:', len(X_train))
    print('Prueba reservada:', len(X_test))

    pipeline = Pipeline([
        ('escalador', StandardScaler()),
        ('knn', KNeighborsClassifier(algorithm='kd_tree', n_jobs=1)),
    ])
    parametros = {'knn__n_neighbors': [3, 5, 7, 11, 15, 21],
                  'knn__weights': ['uniform', 'distance']}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(pipeline, parametros, cv=cv, scoring='roc_auc',
                            n_jobs=2, pre_dispatch=2, refit=True)
    inicio = time.perf_counter()
    busqueda.fit(X_train, y_train)
    modelo = busqueda.best_estimator_
    print('Mejores parámetros:', busqueda.best_params_)
    print(f'ROC-AUC medio de validación: {busqueda.best_score_:.4f}')
    print(f'Tiempo de ajuste y validación: {time.perf_counter() - inicio:.2f} s')

    fig, ax = plt.subplots(figsize=(8, 4))
    resultados = busqueda.cv_results_
    for tipo in ['uniform', 'distance']:
        filas = [i for i, p in enumerate(resultados['params']) if p['knn__weights'] == tipo]
        ks = [resultados['params'][i]['knn__n_neighbors'] for i in filas]
        scores = [resultados['mean_test_score'][i] for i in filas]
        ax.plot(ks, scores, marker='o', label='Voto uniforme' if tipo == 'uniform' else 'Voto por distancia')
    ax.set(xlabel='Número de vecinos K', ylabel='ROC-AUC medio (3 particiones)',
           title='Elección de K usando solo el entrenamiento')
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if not args.sin_ventana:
        plt.show()
    plt.close(fig)

    predicciones = modelo.predict(X_test)
    probabilidades = modelo.predict_proba(X_test)[:, 1]
    referencia = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    exactitud = accuracy_score(y_test, predicciones)
    balanceada = balanced_accuracy_score(y_test, predicciones)
    auc = roc_auc_score(y_test, probabilidades)
    print(f'Total del dataset utilizado: {len(X):,} registros')
    print(f'Exactitud KNN: {exactitud:.2%}')
    print(f'Exactitud balanceada: {balanceada:.2%}')
    print(f'ROC-AUC: {auc:.4f}')
    print(f'Exactitud de referencia: {referencia.score(X_test, y_test):.2%}')
    print()
    print(classification_report(y_test, predicciones, target_names=NOMBRES, digits=4))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, predicciones, display_labels=['Hadrón', 'Gamma'],
        ax=axes[0], colorbar=False, cmap='Blues')
    axes[0].set(title='Predicciones sobre 2,000 registros nuevos', xlabel='Clase predicha', ylabel='Clase real')
    RocCurveDisplay.from_predictions(y_test, probabilidades, name='KNN', ax=axes[1])
    axes[1].plot([0, 1], [0, 1], '--', color='gray', label='Azar')
    axes[1].set(title='Señal gamma frente a fondo hadrónico', xlabel='Falsos positivos (fondo aceptado)',
                ylabel='Verdaderos positivos (señal detectada)')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=140)
    if not args.sin_ventana:
        plt.show()
    plt.close(fig)

    entrada = X_test[:1]
    entrada_escalada = modelo.named_steps['escalador'].transform(entrada)
    distancias, vecinos = modelo.named_steps['knn'].kneighbors(entrada_escalada)
    print('Clase real:', NOMBRES[y_test[0]])
    print('Clase predicha:', NOMBRES[predicciones[0]])
    print('Vecino  Distancia estandarizada  Clase')
    for orden, (distancia, indice) in enumerate(zip(distancias[0], vecinos[0]), start=1):
        print(f'{orden:>6}  {distancia:>22.4f}  {NOMBRES[y_train[indice]]}')

    fig, ax = plt.subplots(figsize=(8, 5))
    columnas = [2, 8]  # fSize y fAlpha; la predicción usa las diez variables.
    for clase, color in [(0, '#b56234'), (1, '#287271')]:
        mask = y_train == clase
        ax.scatter(X_train[mask, columnas[0]], X_train[mask, columnas[1]],
                   s=9, alpha=0.13, color=color, label=NOMBRES[clase])
    ax.scatter(X_train[vecinos[0], columnas[0]], X_train[vecinos[0], columnas[1]],
               s=65, facecolors='none', edgecolors='black', label='Vecinos en 10 dimensiones')
    ax.scatter(entrada[0, columnas[0]], entrada[0, columnas[1]], s=200, marker='*',
               color='#d62728', edgecolors='black', label='Registro de prueba')
    ax.set(xlabel=VARIABLES[columnas[0]], ylabel=VARIABLES[columnas[1]],
           title='Vista de dos características: no es la frontera del modelo completo')
    ax.legend(fontsize=9)
    fig.tight_layout()
    if not args.sin_ventana:
        plt.show()
    plt.close(fig)

if __name__ == '__main__':
    main()
