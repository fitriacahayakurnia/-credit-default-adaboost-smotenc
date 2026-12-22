
import numpy as np


class ManualAdaBoost:

    def __init__(self, n_estimators=4):
        self.n_estimators = n_estimators
        self.stumps = []
        self.feature_names = []

        self.nominal_features = [
            "SEX",
            "EDUCATION",
            "MARRIAGE"
        ]

    # =========================================
    # PREDIKSI DECISION STUMP
    # =========================================
    def _predict_stump(self, X, stump):

        feature_index = stump["feature_index"]
        split_type = stump["split_type"]
        polarity = stump["polarity"]

        values = X[:, feature_index]

        if split_type == "threshold":

            left = values <= stump["threshold"]

            if polarity == -1:
                return np.where(left, -1, 1)
            else:
                return np.where(left, 1, -1)

        elif split_type == "category":

            selected = values == stump["category_value"]

            if polarity == -1:
                return np.where(selected, -1, 1)
            else:
                return np.where(selected, 1, -1)

    # =========================================
    # MENCARI DECISION STUMP TERBAIK
    # =========================================
    def _find_best_stump(self, X, y, weights):

        best_stump = None
        best_error = float("inf")

        total_negative = np.sum(weights[y == -1])
        total_positive = np.sum(weights[y == 1])

        for feature_index in range(X.shape[1]):

            values = X[:, feature_index]
            feature_name = self.feature_names[feature_index]

            # =================================
            # FITUR NOMINAL
            # =================================
            if feature_name in self.nominal_features:

                categories = np.unique(values)

                for category in categories:

                    selected = values == category

                    category_negative = np.sum(
                        weights[selected & (y == -1)]
                    )

                    category_positive = np.sum(
                        weights[selected & (y == 1)]
                    )

                    rest_negative = (
                        total_negative - category_negative
                    )

                    rest_positive = (
                        total_positive - category_positive
                    )

                    # Kategori diprediksi -1
                    error_minus = (
                        category_positive + rest_negative
                    )

                    if error_minus < best_error:

                        best_error = error_minus

                        best_stump = {
                            "feature_index": feature_index,
                            "feature_name": feature_name,
                            "split_type": "category",
                            "category_value": category,
                            "polarity": -1
                        }

                    # Kategori diprediksi +1
                    error_plus = (
                        category_negative + rest_positive
                    )

                    if error_plus < best_error:

                        best_error = error_plus

                        best_stump = {
                            "feature_index": feature_index,
                            "feature_name": feature_name,
                            "split_type": "category",
                            "category_value": category,
                            "polarity": 1
                        }

            # =================================
            # FITUR NUMERIK DAN ORDINAL
            # =================================
            else:

                sorted_index = np.argsort(values)

                sorted_values = values[sorted_index]
                sorted_y = y[sorted_index]
                sorted_weights = weights[sorted_index]

                cumulative_negative = np.cumsum(
                    sorted_weights * (sorted_y == -1)
                )

                cumulative_positive = np.cumsum(
                    sorted_weights * (sorted_y == 1)
                )

                boundaries = np.flatnonzero(
                    sorted_values[:-1] != sorted_values[1:]
                )

                if len(boundaries) == 0:
                    continue

                left_negative = cumulative_negative[boundaries]
                left_positive = cumulative_positive[boundaries]

                right_negative = total_negative - left_negative
                right_positive = total_positive - left_positive

                # Polarity -1
                errors_minus = (
                    left_positive + right_negative
                )

                # Polarity +1
                errors_plus = (
                    left_negative + right_positive
                )

                thresholds = (
                    sorted_values[boundaries] +
                    sorted_values[boundaries + 1]
                ) / 2

                min_minus_index = np.argmin(errors_minus)
                min_plus_index = np.argmin(errors_plus)

                candidates = [
                    (
                        errors_minus[min_minus_index],
                        thresholds[min_minus_index],
                        -1
                    ),
                    (
                        errors_plus[min_plus_index],
                        thresholds[min_plus_index],
                        1
                    )
                ]

                for error, threshold, polarity in candidates:

                    if error < best_error:

                        best_error = error

                        best_stump = {
                            "feature_index": feature_index,
                            "feature_name": feature_name,
                            "split_type": "threshold",
                            "threshold": threshold,
                            "polarity": polarity
                        }

        return best_stump, best_error

    # =========================================
    # TRAINING ADABOOST
    # =========================================
    def fit(self, X, y):

        if hasattr(X, "columns"):

            self.feature_names = list(X.columns)
            X = X.to_numpy()

        else:

            X = np.asarray(X)

            self.feature_names = [
                f"feature_{i}" for i in range(X.shape[1])
            ]

        y = np.asarray(y)

        n_samples = len(y)

        # Bobot awal
        weights = np.full(n_samples, 1 / n_samples)

        self.stumps = []

        print("\n" + "=" * 60)
        print("PROSES PERHITUNGAN MANUAL ADABOOST")
        print("=" * 60)

        for iteration in range(self.n_estimators):

            stump, error = self._find_best_stump(
                X, y, weights
            )

            if stump is None:
                print("Tidak ditemukan Decision Stump.")
                break

            error = np.clip(error, 1e-12, 1 - 1e-12)

            if error >= 0.5:
                print(
                    f"Iterasi {iteration + 1} dihentikan "
                    "karena error >= 0.5"
                )
                break

            # Menghitung alpha
            alpha = 0.5 * np.log(
                (1 - error) / error
            )

            predictions = self._predict_stump(X, stump)

            # Update bobot
            weights = weights * np.exp(
                -alpha * y * predictions
            )

            # Normalisasi bobot
            weights = weights / np.sum(weights)

            stump["error"] = error
            stump["alpha"] = alpha

            self.stumps.append(stump)

            print(f"\nIterasi ke-{iteration + 1}")
            print("Fitur          :", stump["feature_name"])
            print("Jenis pemisahan:", stump["split_type"])

            if stump["split_type"] == "threshold":
                print("Threshold      :", stump["threshold"])
            else:
                print("Kategori       :", stump["category_value"])

            print("Polarity       :", stump["polarity"])
            print("Weighted Error :", error)
            print("Alpha          :", alpha)

            if error < 1e-12:
                print("Error mendekati nol, iterasi dihentikan.")
                break

        print("\nPelatihan AdaBoost selesai.")
        print("=" * 60)

        return self

    # =========================================
    # PREDIKSI AKHIR ADABOOST
    # =========================================
    def predict(self, X):

        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        else:
            X = np.asarray(X)

        final_score = np.zeros(X.shape[0])

        for stump in self.stumps:

            predictions = self._predict_stump(
                X, stump
            )

            final_score += (
                stump["alpha"] * predictions
            )

        return np.where(final_score >= 0, 1, -1)
