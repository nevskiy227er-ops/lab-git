# ============================================================
# ПРАКТИЧНА РОБОТА 5
# Тема: Аналіз та підготовка даних для машинного навчання
# ============================================================

# 1. ІМПОРТ БІБЛІОТЕК
# ============================================================
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

%matplotlib inline

print("=" * 50)
print("ПРАКТИЧНА РОБОТА 5: Аналіз та підготовка даних")
print("=" * 50)


# 2. ЗАВАНТАЖЕННЯ ТА ПЕРВИННИЙ АНАЛІЗ ДАНИХ
# ============================================================
print("\n1. ЗАВАНТАЖЕННЯ ТА ПЕРВИННИЙ АНАЛІЗ ДАНИХ")
print("-" * 40)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name='target')

print(f"\nРозмір даних: {X.shape[0]} зразків, {X.shape[1]} ознак")
print(f"Кількість класів: {len(np.unique(y))}")
print(f"\nНазви ознак: {list(X.columns)}")
print(f"Назви класів: {iris.target_names}")

print("\nСтатистичний опис даних:")
print(X.describe())

print(f"\nПропущені значення: {X.isnull().sum().sum()}")
print(f"Дублікати: {X.duplicated().sum()}")

print(f"\nРозподіл класів:")
print(y.value_counts().sort_index())


# 3. ВІЗУАЛІЗАЦІЯ ДАНИХ
# ============================================================
print("\n2. ВІЗУАЛІЗАЦІЯ ДАНИХ")
print("-" * 40)

plt.figure(figsize=(10, 8))
sns.pairplot(pd.concat([X, y.to_frame('target')], axis=1), 
             hue='target', 
             diag_kind='kde',
             palette='Set1')
plt.suptitle('Парний аналіз ознак Iris dataset', y=1.02)
plt.show()

plt.figure(figsize=(12, 6))
for i, col in enumerate(X.columns):
    plt.subplot(1, 4, i+1)
    sns.boxplot(y=X[col])
    plt.title(col)
plt.tight_layout()
plt.suptitle('Boxplot для виявлення викидів', y=1.05)
plt.show()


# 4. РОЗДІЛЕННЯ НА НАВЧАЛЬНУ ТА ТЕСТОВУ ВИБІРКИ
# ============================================================
print("\n3. РОЗДІЛЕННЯ НА НАВЧАЛЬНУ ТА ТЕСТОВУ ВИБІРКИ")
print("-" * 40)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Навчальна вибірка: {X_train.shape[0]} зразків")
print(f"Тестова вибірка: {X_test.shape[0]} зразків")


# 5. ПОБУДОВА МОДЕЛІ БЕЗ ПІДГОТОВКИ ДАНИХ
# ============================================================
print("\n4. ПОБУДОВА МОДЕЛІ БЕЗ ПІДГОТОВКИ ДАНИХ")
print("-" * 40)

knn_raw = KNeighborsClassifier(n_neighbors=3)
knn_raw.fit(X_train, y_train)

y_pred_raw = knn_raw.predict(X_test)

accuracy_raw = accuracy_score(y_test, y_pred_raw)
print(f"\nТочність (accuracy) на тестовій вибірці: {accuracy_raw:.4f} ({accuracy_raw*100:.2f}%)")

print("\nЗвіт класифікації (без підготовки):")
print(classification_report(y_test, y_pred_raw, target_names=iris.target_names))

print("Матриця плутанини:")
print(confusion_matrix(y_test, y_pred_raw))


# 6. ПІДГОТОВКА ДАНИХ (СТАНДАРТИЗАЦІЯ)
# ============================================================
print("\n5. ПІДГОТОВКА ДАНИХ (СТАНДАРТИЗАЦІЯ)")
print("-" * 40)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Стандартизація виконана (середнє = 0, дисперсія = 1)")


# 7. ПОБУДОВА МОДЕЛІ ПІСЛЯ ПІДГОТОВКИ ДАНИХ
# ============================================================
print("\n6. ПОБУДОВА МОДЕЛІ ПІСЛЯ ПІДГОТОВКИ ДАНИХ")
print("-" * 40)

knn_scaled = KNeighborsClassifier(n_neighbors=3)
knn_scaled.fit(X_train_scaled, y_train)

y_pred_scaled = knn_scaled.predict(X_test_scaled)

accuracy_scaled = accuracy_score(y_test, y_pred_scaled)
print(f"\nТочність (accuracy) на тестовій вибірці: {accuracy_scaled:.4f} ({accuracy_scaled*100:.2f}%)")

print("\nЗвіт класифікації (після підготовки):")
print(classification_report(y_test, y_pred_scaled, target_names=iris.target_names))

print("Матриця плутанини:")
print(confusion_matrix(y_test, y_pred_scaled))


# 8. ПОРІВНЯННЯ РЕЗУЛЬТАТІВ
# ============================================================
print("\n7. ПОРІВНЯННЯ РЕЗУЛЬТАТІВ")
print("-" * 40)

improvement = (accuracy_scaled - accuracy_raw) * 100
print(f"Точність до підготовки:    {accuracy_raw*100:.2f}%")
print(f"Точність після підготовки: {accuracy_scaled*100:.2f}%")
print(f"Покращення:                {improvement:.2f}%")

# Крос-валідація
X_scaled = scaler.fit_transform(X)
cv_raw = cross_val_score(knn_raw, X, y, cv=5)
cv_scaled = cross_val_score(knn_scaled, X_scaled, y, cv=5)

print(f"\nКрос-валідація (5 фолдів):")
print(f"Без підготовки:  {cv_raw.mean():.4f} ± {cv_raw.std():.4f}")
print(f"Після підготовки: {cv_scaled.mean():.4f} ± {cv_scaled.std():.4f}")

# Візуалізація порівняння
plt.figure(figsize=(8, 5))
metrics = ['Accuracy']
raw_scores = [accuracy_raw]
scaled_scores = [accuracy_scaled]

x = np.arange(len(metrics))
width = 0.35

plt.bar(x - width/2, raw_scores, width, label='Без підготовки', color='red', alpha=0.7)
plt.bar(x + width/2, scaled_scores, width, label='Після підготовки', color='blue', alpha=0.7)

plt.ylabel('Точність (accuracy)')
plt.title('Порівняння якості моделі до та після підготовки даних')
plt.xticks(x, metrics)
plt.legend()
plt.ylim(0, 1)
plt.grid(axis='y', alpha=0.3)
plt.show()


# 9. ВИСНОВКИ
# ============================================================
print("\n8. ВИСНОВКИ")
print("-" * 40)

print("""
1. Вихідний датасет Iris не містив пропусків або викидів, але мав різний масштаб ознак.
2. Виконано стандартизацію (StandardScaler) для приведення ознак до однакового масштабу.
3. Модель k-NN (k=3) без підготовки показала точність {:.2f}%.
4. Після стандартизації точність покращилася до {:.2f}% (покращення на {:.2f}%).
5. Алгоритми, чутливі до масштабу (k-NN, SVM, PCA), потребують нормалізації.
6. Якісна підготовка даних суттєво впливає на результат моделі.
""".format(accuracy_raw*100, accuracy_scaled*100, improvement))

print("=" * 50)
print("РОБОТУ ВИКОНАНО ПОВНІСТЮ")
print("=" * 50)