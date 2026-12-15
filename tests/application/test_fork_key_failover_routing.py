"""Fork regression coverage: every route tries the provider's other keys.

Kept in its own file so upstream rewrites of ``test_routing.py`` cannot drop
it. A model runs on its configured key first, then on each other key of its
provider in list order, before the next configured fallback model.
"""

from free_claude_code.application.routing import (
    COMPACT_USER_MARKER,
    ModelRouter,
    ProviderModelCandidate,
)
from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.anthropic import MessagesRequest

KEYS = ["key-one", "key-two", "key-three"]


def _route_keys(
    candidates: tuple[ProviderModelCandidate, ...],
) -> list[tuple[str, int, bool]]:
    return [
        (c.target.provider_model_ref, c.target.api_key_number, c.alternate_key)
        for c in candidates
    ]


def test_primary_model_fails_over_to_each_other_key_in_order() -> None:
    router = ModelRouter(
        settings_from_env(
            {"MODEL": "opencode_go/deepseek-v4.1-flash", "OPENCODE_API_KEY": KEYS}
        )
    )

    route = router.resolve("claude-sonnet-5-5")

    assert route.primary.api_key_number == 1
    assert _route_keys(route.fallbacks) == [
        ("opencode_go/deepseek-v4.1-flash", 2, True),
        ("opencode_go/deepseek-v4.1-flash", 3, True),
    ]


def test_direct_model_selection_gets_the_same_key_failover() -> None:
    router = ModelRouter(
        settings_from_env({"MODEL": "groq/other", "GROQ_API_KEY": KEYS[:2]})
    )

    route = router.resolve("anthropic/groq/picked-model")

    assert route.primary.provider_model_ref == "groq/picked-model"
    assert _route_keys(route.fallbacks) == [("groq/picked-model", 2, True)]


def test_single_key_provider_adds_no_alternates() -> None:
    router = ModelRouter(
        settings_from_env(
            {"MODEL": "opencode_go/deepseek-v4.1-flash", "OPENCODE_API_KEY": "only"}
        )
    )

    assert router.resolve("claude-sonnet-5-5").fallbacks == ()


def test_configured_rows_keep_their_place_among_alternate_keys() -> None:
    router = ModelRouter(
        settings_from_env(
            {
                "MODEL": "opencode_go/deepseek-v4.1-flash",
                "OPENCODE_API_KEY": KEYS[:2],
                "GROQ_API_KEY": KEYS,
                "MODEL_FALLBACKS": [
                    {"model": "groq/fallback", "api_key_number": 2},
                    {"model": "opencode_go/deepseek-v4.1-flash", "api_key_number": 2},
                ],
            }
        )
    )

    route = router.resolve("claude-sonnet-5-5")

    # The configured fallback starts on its own key, and a key that has its
    # own configured row keeps that row's position instead of an alternate.
    assert _route_keys(route.fallbacks) == [
        ("groq/fallback", 2, False),
        ("groq/fallback", 1, True),
        ("groq/fallback", 3, True),
        ("opencode_go/deepseek-v4.1-flash", 2, False),
    ]


def test_compaction_route_fails_over_across_keys() -> None:
    router = ModelRouter(
        settings_from_env(
            {
                "MODEL": "groq/main",
                "MODEL_COMPACT": "groq/compact",
                "GROQ_API_KEY": KEYS[:2],
            }
        )
    )

    request = MessagesRequest.model_validate(
        {
            "model": "claude-sonnet-5-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": COMPACT_USER_MARKER}],
        }
    )

    route = router.resolve_messages_request(request).resolved

    assert route.primary.provider_model_ref == "groq/compact"
    assert _route_keys(route.fallbacks) == [("groq/compact", 2, True)]


def test_alternate_keys_come_before_the_next_fallback_model() -> None:
    router = ModelRouter(
        settings_from_env(
            {
                "MODEL": "opencode_go/deepseek-v4.1-flash",
                "OPENCODE_API_KEY": KEYS[:2],
                "GROQ_API_KEY": "groq-key",
                "MODEL_FALLBACKS": [{"model": "groq/fallback"}],
            }
        )
    )

    assert _route_keys(router.resolve("claude-sonnet-5-5").fallbacks) == [
        ("opencode_go/deepseek-v4.1-flash", 2, True),
        ("groq/fallback", 1, False),
    ]
