"""What a draft reply is allowed to say: a short policy text per label.

Tallybook and its policies are invented. In a real service this text would
come from the support team's own handbook.

This is the whole of what the drafting model knows about the company. It is
short enough to send with every request. Part 2 of the book replaces it with
retrieval, for when the handbook is too long to send.
"""

POLICIES = {
    "urgent": (
        "Lost data and wrong amounts on invoices go to the on-call engineer at once. "
        "Tell the customer an engineer has been alerted. Do not guess at the cause. "
        "A deleted client or invoice can be restored by an agent within 30 days."
    ),
    "retention": (
        "A cancellation takes effect at the end of the period already paid for. "
        "Invoices stay available to download for 90 days after that. "
        "An agent may offer something to a customer who is leaving. A draft must not offer anything."
    ),
    "billing": (
        "Only an agent can approve a refund, after checking the charge in the billing system. "
        "A charge made twice is refunded in full once confirmed. "
        "A plan change made by mistake can be undone within 14 days of the charge. "
        "An approved refund goes back to the original payment method within 10 business days. "
        "A yearly plan costs the same as 10 months of the monthly plan."
    ),
    "account": (
        "The account owner adds users under Settings, then Team. "
        "A password reset email is valid for 60 minutes and may land in the spam folder. "
        "An agent can change the email address on an account after checking who is asking."
    ),
    "bug": (
        "Ask for the browser and its version, and the steps that lead to the problem, if the ticket does not give them. "
        "Do not promise a date for a fix."
    ),
    "feature": (
        "Thank the customer and say the request has been passed to the product team. "
        "Do not promise that it will be built, and do not give a date."
    ),
}

# Tickets with this label get no draft. They are thank-you notes, spam and things we cannot place.
NO_DRAFT = {"other"}
