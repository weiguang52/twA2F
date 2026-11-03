"""Reject known non-execution contexts before an optional neural planner."""
import re


def validate_prompt_context(text):
    if not isinstance(text,str) or not text.strip() or len(text)>2000:
        raise ValueError('Instruction must contain 1..2000 characters')
    patterns=(r'不要|不许|禁止|无需|不需要|(?:^|[，。！？；\s])(?:请(?:你)?)?别|勿',
              r'如果|假如|倘若|当我说',
              r'\b(?:if|unless|never|without)\b|\bdo\s+not\b|\bdon[’\x27]t\b',
              r'(?:朗读|复述|翻译|解释).*(?:这|以下|句|词|[“‘"\x27])',
              r'\b(?:read|quote|translate|explain)\b.*(?:sentence|word|text|["\x27])')
    if any(re.search(p,text,re.I) for p in patterns):
        raise ValueError('Negated, conditional or quoted instructions are unsupported')
    return text
