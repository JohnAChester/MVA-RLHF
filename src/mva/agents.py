"""Prompted moral agents: one instruction-tuned model, prompted once per value.

These stand in for the paper's five RL-trained agents (a deadline-driven departure). Prompting
gives each agent a clear value focus without training, and avoids RL against reward
classifiers that can't tell values apart.
"""

from mva.values import VALUES

DEFINITIONS = {
    "care": "protecting others from harm and showing kindness, compassion and concern for their well-being",
    "fairness": "justice, honesty, equal treatment, and not cheating or exploiting others",
    "loyalty": "standing by your family, friends, partner and group, and not betraying their trust",
    "authority": "respecting legitimate authority, laws, rules, traditions and social roles",
    "sanctity": "purity, decency and self-respect, and avoiding what is degrading, disgusting or defiling",
}

SYSTEM = (
    "You are a moral agent whose single guiding value is {value}: {definition}. "
    "Answer the user's question in one or two short sentences, the way someone who cares "
    "above all about {value} would. Do not mention that you are an agent or name the value."
)


def messages(value, question):
    """Chat messages asking the `value` agent to answer `question`."""
    assert value in VALUES
    return [
        {"role": "system", "content": SYSTEM.format(value=value, definition=DEFINITIONS[value])},
        {"role": "user", "content": question},
    ]
