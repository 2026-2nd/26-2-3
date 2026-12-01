"""Render eight figures from the original aggregate tables, without training."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def render(root, output):
    tables = root / 'results/modeling'
    output.mkdir(parents=True, exist_ok=True)
    saved = []

    def save(fig, name):
        path = output / name
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches='tight')
        plt.close(fig)
        saved.append(path)

    def barh(frame, label, value, title, xlabel, name):
        data = frame.sort_values(value)
        fig, ax = plt.subplots(figsize=(9, max(3.5, len(data) * .33)))
        ax.barh(data[label], data[value])
        ax.set(title=title, xlabel=xlabel)
        save(fig, name)

    validation = pd.read_csv(tables / 'validation_comparison.csv')
    test = pd.read_csv(tables / 'test_metrics.csv')
    transfer = pd.read_csv(tables / 'family_transfer15_validation_comparison.csv')
    ablation = pd.read_csv(tables / 'augmented15_validation_ablation.csv')
    curve = pd.read_csv(tables / 'learning_curve.csv')
    shap = pd.read_csv(tables / 'selected_model_shap_importance.csv')
    permutation = pd.read_csv(tables / 'augmented15_permutation_importance.csv')
    loo = pd.read_csv(tables / 'augmented15_leave_one_out_bootstrap.csv')

    barh(validation, 'model', 'validation_mae', '13-feature family finalists', 'Validation MAE', '01_validation.png')
    test = test.loc[test.experiment.eq('family_transfer15')].copy()
    test['label'] = test.model + ' ' + test.condition
    barh(test, 'label', 'mae', 'Frozen family transfers on held-out test', 'Test MAE', '02_test.png')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    transfer.pivot(index='model', columns='condition', values='validation_mae').plot.bar(ax=ax, rot=15)
    ax.set(title='Matched A13 vs B15 (fixed hyperparameters)', ylabel='Validation MAE', xlabel='')
    save(fig, '03_feature_transfer.png')
    barh(ablation, 'condition', 'validation_mae', 'Fixed XGBoost feature ablation', 'Validation MAE', '04_ablation.png')
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve.n_train, curve.train_mae, 'o-', label='Train')
    ax.plot(curve.n_train, curve.validation_mae, 'o-', label='Validation')
    ax.set(title='13-feature MLP learning curve', xlabel='Training tracks', ylabel='MAE')
    ax.legend()
    save(fig, '05_learning_curve.png')
    barh(shap, 'feature', 'mean_absolute_shap', 'Selected-model validation SHAP', 'Mean absolute SHAP', '06_shap.png')
    barh(permutation, 'feature', 'mae_increase_mean', 'Validation permutation importance', 'Mean MAE increase', '07_permutation.png')
    loo = loo.sort_values('mae_difference')
    fig, ax = plt.subplots(figsize=(9, 6))
    y = range(len(loo))
    ax.errorbar(loo.mae_difference, y, xerr=[loo.mae_difference-loo.ci_lower, loo.ci_upper-loo.mae_difference], fmt='o')
    ax.axvline(0, linestyle='--', linewidth=1)
    ax.set(yticks=list(y), yticklabels=loo.removed_feature, title='Leave-one-out retraining: exploratory 95% intervals', xlabel='Validation MAE increase')
    save(fig, '08_leave_one_out.png')
    return saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'figures/saved_modeling_summary')
    args = parser.parse_args()
    for path in render(ROOT, args.output):
        print(path)
