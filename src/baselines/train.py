"""Train a TF-IDF logistic regression model on the released synthetic split."""

import itertools
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.records import TOKEN_RE
from src.evaluation.metrics import action_metrics


def sentence_data(records):
    sentences = [s for row in records for s in row['sentences']]
    return [s['text'] for s in sentences], [s['actionable'] for s in sentences]


def fit(train, validation, config):
    settings = config['tfidf_logreg']
    train_text, train_y = sentence_data(train)
    val_text, val_y = sentence_data(validation)
    best_key = None
    best_pipeline = None
    best_trial = None
    trials = []
    grid = itertools.product(settings['ngram_ranges'], settings['min_df'],
                             settings['class_weight'], settings['c'])
    started = perf_counter()
    for ngrams, min_df, weight, c in grid:
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, token_pattern=TOKEN_RE.pattern,
                                      ngram_range=tuple(ngrams), min_df=min_df, sublinear_tf=True)),
            ('logreg', LogisticRegression(C=c, class_weight=weight, solver='liblinear',
                                           max_iter=2000, random_state=config['random_seed'])),
        ])
        before = perf_counter()
        pipeline.fit(train_text, train_y)
        fit_seconds = perf_counter() - before
        probabilities = pipeline.predict_proba(val_text)[:, 1]
        for threshold in settings['thresholds']:
            scores = action_metrics(val_y, [int(p >= threshold) for p in probabilities])
            trial = {'ngram_range': ngrams, 'min_df': min_df, 'class_weight': weight, 'C': c,
                     'threshold': threshold, 'fit_seconds': fit_seconds, 'f1': scores['f1'],
                     'precision': scores['precision'], 'recall': scores['recall']}
            trials.append(trial)
            key = (scores['f1'], scores['precision'], -abs(threshold - 0.5))
            if best_key is None or key > best_key:
                best_key, best_pipeline, best_trial = key, pipeline, trial
    return best_pipeline, best_trial, trials, perf_counter() - started


def coefficient_rows(pipeline, n=15):
    terms = pipeline['tfidf'].get_feature_names_out()
    values = pipeline['logreg'].coef_[0]
    ranked = sorted(zip(terms, values), key=lambda row: (row[1], row[0]))
    return [{'feature': term, 'coefficient': float(value), 'direction': direction}
            for direction, rows in (('informational', ranked[:n]), ('actionable', ranked[-n:][::-1]))
            for term, value in rows]
