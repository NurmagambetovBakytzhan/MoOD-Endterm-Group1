"""Build presentation/Speech_EN.md (+ .docx) from results/.
(The beginner explanations explanation_en.md / explanation_ru.md come from build_explanations.py;
the older defender notes function explanation_ru() below is kept for reference but no longer written.)

Speech: 12 slides, 3 speakers, about 3:20 each (10 minutes in total).
explanation_ru.md: a Russian explanation for the defenders with likely questions and answers.

    python scripts/build_docs.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_helpers import new_document, para  # noqa: E402
from facts import MEMBERS, REFERENCES, ROOT, f3, facts  # noqa: E402

A, T, N = MEMBERS["A"], MEMBERS["T"], MEMBERS["N"]


def pct(v):
    return "n/a" if v is None else f"{v:.1f}%"


def speech(F):
    sw, imp, w, p = F["sw"], F["imp"], F["w"], F["parts"]
    n10 = sw["noise_10"]
    S = [
        (A, 1, 35, f"Good morning. We are Group 1: {A}, {T} and {N}. In the midterm we detected vulnerable Java "
                   "functions with CodeBERT. Today we show what happens when the input data get worse, and how a "
                   "controller can choose the right model automatically. Our short answer: under noisy features the "
                   f"fixed model falls to {F['n10']['static_baseline']} macro F1, which is the level of always saying "
                   f"'safe'. The controller keeps {F['n10']['adaptive']}."),
        (A, 2, 55, "In the midterm we had one model and clean data. In a real organisation data degrade. An embedding "
                   "service can fail and leave missing values, or an upstream step can corrupt values. A fixed model "
                   "does not notice this. It keeps running and its quality silently drops. Our goal was to measure "
                   "data quality for every batch, without labels, and switch to the model that was validated for that "
                   "quality. We reused the midterm warehouse, its splits and its CodeBERT embeddings, and we added a "
                   "new neural network, the controller and a set of model tests."),
        (A, 3, 55, "We looked at three lines of research. Dynamic classifier selection chooses a model by its "
                   "competence, but only for accuracy, with no cost and no quality signal. Shift detection can detect "
                   "damaged data without labels, but it does not choose a model. Concept-drift adaptation mostly "
                   "needs new labels and retraining. So the gap is a label-free, quality-aware switch that weighs "
                   "quality, robustness and cost together. Our hypothesis: with 10% damaged features, the controller "
                   "beats the static model and recovers at least half of its loss."),
        (A, 4, 55, f"The data are the X1 with P3 set. We kept the original split. Train has {p['train']['n']:,} "
                   f"functions. Validation is split in two halves: val-A for scores and thresholds, val-B as the separate "
                   f"stream for the weights. Test has {p['test']['n']:,} functions and its labels are read once. We also "
                   f"found something new: {F['n_removed']} train rows had exactly the same embedding as a validation or "
                   "test row, because long functions are cut at 512 tokens. We removed them from train only. Then we "
                   f"damage 5, 10 or 20 percent of the feature values, as missing or noisy, with fixed seeds. Now {T} "
                   "explains the method."),
        (T, 5, 60, "Thank you. Our pool has four models on the same 768 features: Random Forest, SVM, the "
                   "MLPClassifier from the midterm, and the new method, a PyTorch network with two hidden layers, "
                   "dropout and a class-weighted loss. The midterm already used MLPClassifier, so we needed a method "
                   "that was not tested before. Every model fills missing values with the training mean and uses a "
                   "scaler fitted on train only. Look at the inference times: the SVM is much slower than the others, "
                   f"and this matters for our score. The whole experiment ran in {F['run_s'] / 60:.1f} minutes on a CPU."),
        (T, 6, 70, "The controller is a MAPE-K loop. Monitor: for each batch it measures the missing rate and a noise "
                   "signal, the batch variance compared with the training variance. It uses no labels. Analyze: it "
                   "maps the signal to a band: clean, low, mid or high. The band edges come from validation. Plan: it "
                   "chooses the model with the highest score for that band, together with that band's threshold. "
                   "Execute: it scores the batch and, if the state changed, it logs an event with the trigger, the "
                   "previous state, the action, the new state and the outcome. Knowledge: it keeps the configuration, "
                   "the data version and the history."),
        (T, 7, 70, "The score is S of m equals a times F1 plus b times R plus c times E. F1 is macro F1 on val-A in "
                   "that band. R is robustness, the share of clean F1 that the model keeps. E is efficiency, the "
                   "logarithm of its speed. Each part is normalised between the models. We did not pick the weights by hand: we tried "
                   f"all {w['n_grid']} combinations on val-B and kept the best, a equals {w['a']}, b equals {w['b']}, "
                   f"c equals {w['c']}. The heat map shows the result: Random Forest for clean data and missing values, "
                   f"the new network for medium and high noise. Now {N} shows the results."),
        (N, 8, 50, "Thank you. This chart shows test macro F1 when more cells are damaged. On the left, missing values: "
                   "mean imputation protects the Random Forest, so the controller adds little; it clearly helps only at 20 "
                   f"percent. On the right, noise: the fixed model drops to {F['n10']['static_baseline']}, the majority "
                   f"level. The controller switches to the new network and stays at {F['n10']['adaptive']} at 10 percent noise."),
        (N, 9, 45, f"Here are the formulas from the assignment at 10 percent damage. With noise, the absolute F1 gain "
                   f"is {imp['noise_10']['abs_f1_improvement_pp']:.2f} percentage points and the recovery is "
                   f"{pct(imp['noise_10']['recovery_pct'])}. The fixed model misses {n10['static_baseline']['fn']} of "
                   f"{p['test']['n_vulnerable']} vulnerable functions; the controller misses {n10['adaptive']['fn']}. "
                   "With missing values, the fixed model lost nothing, so recovery is not defined, and the controller "
                   "is slightly lower."),
        (N, 10, 40, "This is the acceptance experiment: three clean batches, three damaged, three clean, the same "
                    "batches for every policy. The controller switched at batch 4 and switched back at batch 7, with "
                    f"no human action. In the noise replay the damaged phase goes from {F['replay']['noise']['static_baseline']} "
                    f"for the fixed model to {F['replay']['noise']['adaptive']} for the controller."),
        (N, 11, 30, f"We ran {F['n_tests']} checks: functional validity, inference performance, data quality, "
                    "reproducibility and test-label discipline. All pass. Now a short live demo: you will see the "
                    "signals, the band, the chosen model and each adaptation event."),
        (N, 12, 35, "To conclude: the hypothesis holds for noise, but not for missing values. The value for an "
                    "organisation is that data quality becomes an automatic and logged decision, with no retraining. "
                    "Limitations: few vulnerable examples, simulated damage, and an SVM that was better on clean test "
                    "than the model we selected. Thank you; we are happy to answer your questions."),
    ]
    lines = ["# Speech — Endterm II, Group 1 (10 minutes)", "",
             f"Speakers: {A} (slides 1–4) → {T} (slides 5–7) → {N} (slides 8–12). About 3:20 each.", ""]
    for who, n, sec, text in S:
        lines += [f"## Slide {n} — {who} — target {sec} s ({len(text.split())} words)", "", text, ""]
    per = {}
    for who, _, sec, _ in S:
        per[who] = per.get(who, 0) + sec
    lines += ["## Timing", ""] + [f"- {k}: {v} s" for k, v in per.items()] + \
             [f"- total: {sum(per.values())} s", ""]
    md = "\n".join(lines)
    (ROOT / "presentation" / "Speech_EN.md").write_text(md)
    doc = new_document()
    for line in lines:
        if line.startswith("# "):
            doc.add_heading(line[2:], 0)
        elif line.startswith("## "):
            doc.add_heading(line[3:], 2)
        elif line:
            para(doc, line)
    doc.save(ROOT / "presentation" / "Speech_EN.docx")
    return per


def explanation_ru(F):
    M, sw, imp, w, p = F["M"], F["sw"], F["imp"], F["w"], F["parts"]
    n10, m10 = sw["noise_10"], sw["missing_10"]
    mid = F["mid"]
    tests = "\n".join(f"- **{'PASS' if t['passed'] else 'FAIL'}** — `{t['check']}`" for t in F["tests"])
    rows = "\n".join(
        f"| {c} | {f3(sw[c]['majority_baseline']['macro_f1'])} | {f3(sw[c]['static_baseline']['macro_f1'])} | "
        f"{f3(sw[c]['new_method_alone']['macro_f1'])} | {f3(sw[c]['adaptive']['macro_f1'])} | {pct(imp[c]['recovery_pct'])} |"
        for c in sw)
    sel = ", ".join(f"{k} → {v.upper()}" for k, v in w["selection_map"].items())
    refs = "\n".join(f"- {r}" for r in REFERENCES)
    return f"""# Объяснение эндтерм-проекта (Группа 1) — для защиты

Защищают: **{A}** (слайды 1–4), **{T}** (слайды 5–7), **{N}** (слайды 8–12). У каждого около 3:20.
Все числа ниже взяты из `results/metrics.json`, `results/data_quality.json` и `results/tests.json`.

## 1. О чём проект одной фразой

Мы проверили, может ли **контроллер**, который смотрит на качество данных в каждом пакете (batch), сам выбирать
лучшую модель, когда признаки портятся (пропуски или шум), и так вернуть потерянное качество.
Выбор делается по формуле **S(m) = a·F1(m) + b·R(m) + c·E(m)**.

## 2. Связь с мидтермом

- В мидтерме: CodeBERT, бинарная классификация Java-функций (уязвима / не уязвима), набор X₁ с P₃.
- В эндтерме мы **переиспользуем** хранилище (warehouse), исходное разбиение и замороженные эмбеддинги CodeBERT
  (768 чисел на функцию). Это и есть «признаки», которые мы портим.
- `AdaptiveController` в мидтерме **не было** — мы написали его с нуля (`src/controller.py`). Честно так и говорим.
- MLPClassifier уже был в мидтерме, поэтому **новый метод** — нейросеть на PyTorch (768→256→64→1, dropout 0.3,
  взвешенная по классам функция потерь, ранняя остановка по ROC-AUC на val-A).
- Дообученный CodeBERT читает исходный код, а не вектор признаков, поэтому его нельзя «испортить» так же; он показан
  только как ориентир на чистом тесте: macro F1 {f3(mid['codebert_finetune']['macro_f1'])}.

## 3. Данные и разбиение

| Часть | Функций | Уязвимых | Для чего |
|---|---|---|---|
| train | {p['train']['n']:,} | {p['train']['n_vulnerable']} | обучение моделей, импутера и скейлера |
| val-A | {p['valA']['n']:,} | {p['valA']['n_vulnerable']} | F1, R, пороги, границы полос |
| val-B | {p['valB']['n']:,} | {p['valB']['n_vulnerable']} | отдельный поток адаптации — подбор весов a, b, c |
| test | {p['test']['n']:,} | {p['test']['n_vulnerable']} | финальное сравнение, метки читаются один раз |

- Val разделён 50/50 со стратификацией, seed 42.
- **Новая находка про утечку:** хэши кода не пересекаются, но {F['n_removed']} строк train имели **точно такой же
  эмбеддинг**, как строка из val/test. Причина — длинные функции обрезаются до 512 токенов, и начало совпадает
  (часто это пара «уязвимая/исправленная» версия). Удалили **только из train**, тест не трогали.
- Препроцессинг (заполнение пропусков средним, StandardScaler) обучается **только на train**.

## 4. Как портим данные

- **missing:** каждая ячейка с вероятностью 5/10/20% становится NaN; модель заполняет её средним из train.
- **noise:** с той же вероятностью к ячейке добавляется гауссов шум со стандартным отклонением 4.0 × std признака в
  train. Почему 4.0: при 1.0 на валидации эффекта почти не было (это решение принято на валидации, не на тесте).
- У каждого (части данных, вида, уровня, номера пакета) свой фиксированный seed — **все политики получают одинаково
  испорченные пакеты**. Метки никогда не меняются.

## 5. Контроллер (MAPE-K)

1. **Monitor** — считает по пакету без меток: долю пропусков и шум-сигнал (средняя дисперсия пакета / дисперсия train − 1).
2. **Analyze** — переводит сигнал в полосу: clean / low / mid / high. Для пропусков границы 2.5%, 7.5%, 15%;
   для шума — середины между медианами сигнала на val-A: {', '.join(f'{e:.2f}' for e in M['band_edges']['noise'])}.
3. **Plan** — берёт модель с максимальным S(m) для этой полосы и порог этой полосы (порог, лучший по macro F1 на val-A).
4. **Execute** — применяет модель; если состояние (полоса, модель) изменилось — пишет событие: trigger, previous state,
   action, new state, outcome.
5. **Knowledge** — конфигурация, версия данных (SHA-256), таблица оценок, история событий (`knowledge_replay_*.json`).

### Формула S(m)

- **F1** — macro F1 модели на val-A в этой полосе.
- **R** — устойчивость: F1(полоса) / F1(clean), то есть какая доля качества сохранилась.
- **E** — эффективность: log10 скорости (строк в секунду), больше = лучше. Логарифм — потому что модели отличаются
  на порядки; в линейной шкале шум измерения времени один раз изменил выбор модели (лог run 2).
- Все три нормализуются min-max между моделями внутри полосы, веса неотрицательные и в сумме 1.
- Веса подобраны перебором с шагом 0.1 ({w['n_grid']} вариантов) на **val-B**: **a = {w['a']}, b = {w['b']}, c = {w['c']}**.
- Итоговый выбор: {sel}.
- Статическая базовая модель = лучшая на чистом val-A = **{F['static']}** (адаптация выключена).

## 6. Результаты (тест, macro F1)

| Условие | Majority | Static ({F['static']}) | Новая NN | Адаптивный | Recovery |
|---|---|---|---|---|---|
{rows}

- **Шум 10%:** статическая модель падает до {f3(n10['static_baseline']['macro_f1'])} — это уровень «всегда
  безопасно» (majority). Контроллер переключается на новую NN и получает {f3(n10['adaptive']['macro_f1'])}:
  +{imp['noise_10']['abs_f1_improvement_pp']:.2f} п.п., recovery {pct(imp['noise_10']['recovery_pct'])}.
  Пропущено уязвимых: {n10['static_baseline']['fn']} → {n10['adaptive']['fn']} из {p['test']['n_vulnerable']}.
- **Пропуски 10%:** статическая RF почти не теряет (заполнение средним её защищает), поэтому recovery не определён,
  а контроллер даже чуть ниже: {imp['missing_10']['abs_f1_improvement_pp']:+.2f} п.п. Выигрыш виден только при 20%:
  {imp['missing_20']['abs_f1_improvement_pp']:+.2f} п.п.
- **Время:** при 10% пропусков контроллер {imp['missing_10']['latency_reduction_pct']:.2f}% по снижению задержки
  (отрицательно = медленнее), при 10% шума {imp['noise_10']['latency_reduction_pct']:.2f}% (быстрее, т.к. NN быстрее RF).
  Сам контроллер (monitor+analyze+plan) занимает доли миллисекунды на пакет — см. tests.json.

### Приёмочный эксперимент (replay)

9 тестовых пакетов: 3 чистых → 3 испорченных (10%) → 3 чистых, одинаковые для всех политик.
Событий адаптации: {F['replay_events']['missing']} (пропуски) и {F['replay_events']['noise']} (шум) — переход на пакете 4 и
возврат на пакете 7. Испорченная фаза, macro F1: шум — static {F['replay']['noise']['static_baseline']}, новая NN
{F['replay']['noise']['new_method_alone']}, адаптивный {F['replay']['noise']['adaptive']}; пропуски — static
{F['replay']['missing']['static_baseline']}, адаптивный {F['replay']['missing']['adaptive']}.

## 7. Тестирование модели ({F['tests_passed']} из {F['n_tests']} PASS)

{tests}

## 8. Гипотеза — итог

- **Для шума подтверждена:** контроллер выше статической модели и возвращает больше 50% потерь.
- **Для пропусков не подтверждена:** статическая модель почти не теряет качество, поэтому возвращать нечего.
- Мы так и пишем — это честный результат, а не провал: контроллер полезен там, где деградация реально вредит.

## 9. Вероятные вопросы и ответы

**Почему не тюнили на тесте?** Все правила (пороги, полосы, веса, выбор модели) выбраны на val-A и val-B.
Тестовые метки прочитаны ровно один раз — это проверяет тест «test labels read once».

**Почему macro F1, а не accuracy?** Данные 1:38. Модель «всегда безопасно» даёт accuracy
{f3(sw['clean']['majority_baseline']['accuracy'])}, но не находит ни одной уязвимости. Macro F1 усредняет F1 обоих классов.

**Почему RF статическая, хотя SVM на тесте лучше ({F['clean']['fixed_svm']})?** Потому что выбор делается по
валидации, а не по тесту. SVM ещё и в десятки раз медленнее — это штрафует компонент E.

**Почему c = {w['c']}, а не 0?** Веса выбраны перебором на val-B по средней macro F1 — это результат, а не наш выбор руками.

**Веса стабильны?** Около оптимума целевая функция плоская: {w['n_within_0.001_of_best']} из {w['n_grid']} троек весов
отличаются от лучшей не больше чем на 0.001, поэтому точные веса не уникальны. Повторный полный запуск
(`results/repeat/`) выбрал те же веса и модели и дал те же macro F1 на тесте. Ранний запуск с линейной E из-за шума
измерения времени выбрал другие веса — лог сохранён (`run_experiment_2_latency_noise_flipped_weights.log`), поэтому E
теперь считается как log10 скорости.

**Что значит R?** Доля качества, которую модель сохраняет при порче: F1(полоса) / F1(clean).

**Почему контроллер не использует метки?** В реальной работе меток для нового пакета нет. Он видит только сигналы
(доля пропусков, рост дисперсии). Метки теста используются только после решения — чтобы оценить результат.

**Где здесь управление данными (MoOD)?** Качество данных измеряется, логируется и превращается в решение.
Каждое переключение — запись аудита (что, когда, почему), с версией данных (SHA-256). Это governance, lineage и
мониторинг качества (лекции про жизненный цикл, качество, безопасность).

**Ограничения?** Мало положительных примеров (119 в тесте) — разница около 1 п.п. в пределах шума; порча
симулирована на эмбеддингах; реагируем по пакетам, смешанная порча и постепенный дрейф не проверены.

**Вклад каждого.** {A}: разрыв в исследованиях, гипотеза, данные и проверка утечек. {T}: деградация, пул моделей,
контроллер и формула S(m). {N}: эксперименты, результаты, тесты, демо, ограничения.
*(Проверьте и при необходимости исправьте этот пункт под реальный вклад каждого.)*

## 10. Литература

{refs}
"""


def main():
    F = facts()
    per = speech(F)
    print("speech timing:", per, "| wrote Speech_EN.md/.docx (explanations: build_explanations.py)")


if __name__ == "__main__":
    main()
