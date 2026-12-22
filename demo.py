"""Synthetic test words for layout only. Replace with Generator tensors in production."""

import numpy as np

BLOCKS = [
    dict(kind="title", text="Assignment No. 03"),
    dict(kind="meta", text="Module Four     |     Financial Accounting"),
    dict(kind="heading", text="Question 01"),
    dict(text="Prepare a bank reconciliation statement for the month of June."),
    dict(kind="heading", text="Bank reconciliation statement"),
    dict(kind="row", text="Particulars", amount="Rs."),
    dict(kind="row", text="Balance as per bank statement", amount="50,000"),
    dict(kind="bullet", text="Add deposits in transit", amount="8,500"),
    dict(kind="bullet", text="Less outstanding cheques", amount="3,000"),
    dict(kind="total", text="Adjusted bank balance", amount="55,500"),
    dict(kind="heading", text="Cash book"),
    dict(kind="row", text="Balance as per cash book", amount="54,000"),
    dict(kind="bullet", text="Add interest received", amount="2,000"),
    dict(kind="bullet", text="Less bank charges", amount="500"),
    dict(kind="total", text="Adjusted book balance", amount="55,500"),
    dict(kind="heading", text="Conclusion"),
    dict(
        text="Both adjusted balances agree. The deposit and the outstanding cheques explain the timing differences."
    ),
    dict(text="Record the interest and bank charges in the cash book."),
]


from vision.assignment import tokens
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

BLOCKS.extend(
    [
        dict(kind="heading", new_page=True, text="Question 02"),
        dict(
            text="Prepare the journal entries for the items that appear on the bank statement but have not yet been recorded in the cash book."
        ),
        dict(kind="heading", text="Journal entries"),
        dict(kind="row", text="Account", debit="Debit", credit="Credit"),
        dict(kind="row", text="Cash at bank", debit="2,000"),
        dict(kind="row", text="Interest income", credit="2,000"),
        dict(kind="row", text="Bank charges", debit="500"),
        dict(kind="row", text="Cash at bank", credit="500"),
        dict(kind="total", text="Total", debit="2,500", credit="2,500"),
        dict(kind="heading", text="Why the balances differ"),
        dict(
            text="A deposit in transit has already been recorded by the business. The bank will include it when the deposit clears."
        ),
        dict(
            text="An outstanding cheque works the other way. The business has reduced its cash balance, but the bank will record the payment later."
        ),
        dict(kind="heading", text="Final check"),
        dict(
            text="The cash book increases by 1,500 after both entries. Its new balance of 55,500 agrees with the adjusted bank statement."
        ),
    ]
)


def fixture(blocks):
    """Font-based preview only. No handwriting model is invoked."""
    font = ImageFont.truetype(
        str(Path(__file__).parent / "assets/Caveat_400Regular.ttf"), 92
    )
    for token in tokens(blocks):
        x, y, r, b = font.getbbox(token)
        image = Image.new("L", (r - x + 16, b - y + 16), 255)
        ImageDraw.Draw(image).text((8 - x, 8 - y), token, font=font, fill=0)
        yield np.array(image)
