from engine.data.quality import score_conversation


def test_flags_boilerplate_and_speculation():
    score, flags = score_conversation([
        {"role": "user", "content": "Где Айболит взял новую лапку для зайчика?"},
        {"role": "assistant", "content": "Исходя из общей логики сказочных произведений, можно предположить, что Айболит нашел способ помочь зайчику. Это лишь предположение."},
    ])
    assert score < 100
    assert "unsupported_speculation" in flags


def test_flags_disproportionately_long_answer():
    score, flags = score_conversation([
        {"role": "user", "content": "Объясни, что такое атом и как он устроен?"},
        {"role": "assistant", "content": ("Атом состоит из ядра и электронной оболочки. " * 90)},
    ])
    assert score < 100
    assert "disproportionately_long" in flags


def test_short_direct_answer_can_score_well():
    score, flags = score_conversation([
        {"role": "user", "content": "Сколько будет 2 + 2?"},
        {"role": "assistant", "content": "4."},
    ])
    assert score >= 70
    assert "low_information_answer" not in flags
