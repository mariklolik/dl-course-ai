# ДЗ 8. Агентские паттерны

Реализованы Reflection и Multi-agent для помощника по путешествиям. Reflection передаёт черновик отдельному критику. Multi-agent делегирует поиск перелётов, жилья и досуга специалистам и объединяет их результаты.

[Условие задания](https://github.com/soundwave-77/agents_seminar/blob/79818bd6b96c412a0a41241fb86af8228ec78c47/HOMEWORK.md) · [Код](https://github.com/mariklolik/agents_seminar/tree/769286e1404974cd5a169e8e2dc598e28d7a8e2a) · [PR для сдачи](https://github.com/soundwave-77/agents_seminar/pull/20) · [Отчёт](SOLUTION.md)

В [solution.patch](solution.patch) сохранены изменения к исходному коммиту `79818bd6b96c412a0a41241fb86af8228ec78c47`. В каталоге семинара примените патч через `git apply /путь/к/solution.patch` или используйте готовую ветку из ссылки выше.

В Streamlit сгенерированы 20 диалогов и выставлены 60 оценок. Multi-agent лидирует по выполнению задачи (0,350). Все три паттерна набрали 0,275 за качество диалога. По оформлению лидирует ReAct (0,300). Прошли 39 тестов и Ruff.
