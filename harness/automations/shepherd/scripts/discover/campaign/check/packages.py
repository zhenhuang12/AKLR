"""The source trees a sample's frames come from. Everything that asks which framework a frame is of asks here: a list
of its own that left one out would refuse every answer for that framework."""

FRAMEWORKS = ("sglang", "vllm")
# whose functions AKLR can hook
HOOKABLE = (*FRAMEWORKS, "aiter")
PACKAGES = ("aklr", "aiter", *FRAMEWORKS)
