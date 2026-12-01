"""Measured additional supports along one accepted disassembly branch."""


def support_metrics(chain):
    # Native ASAP returns parts_fix after removing the permanent base from the list.
    counts = [len(step['additional_support']) for step in chain]
    return dict(support_steps=counts, max_additional_support=max(counts, default=None),
                cumulative_additional_support=sum(counts) if counts else None)
