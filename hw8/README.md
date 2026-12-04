# ДЗ 8. Агентские паттерны

Реализованы Reflection и Multi-agent для помощника по путешествиям. Reflection передаёт черновик отдельному критику. Multi-agent делегирует поиск перелётов, жилья и досуга специалистам и объединяет их результаты.

[Условие задания](https://github.com/soundwave-77/agents_seminar/blob/79818bd6b96c412a0a41241fb86af8228ec78c47/HOMEWORK.md) · [Ветка с кодом](https://github.com/mariklolik/agents_seminar/tree/0f99ffb2e6a4e8b3350a3976206e8fb62491b109) · [Черновик PR для сдачи](https://github.com/soundwave-77/agents_seminar/pull/20)

В [solution.patch](solution.patch) сохранены изменения к исходному коммиту `79818bd6b96c412a0a41241fb86af8228ec78c47`. В каталоге семинара примените патч через `git apply /путь/к/solution.patch` или используйте готовую ветку из ссылки выше.

Офлайн-проверка `uv run --locked --env-file .env.example make test lint` прошла. Метрики появятся после генерации 20 диалогов и их оценки в Streamlit.
