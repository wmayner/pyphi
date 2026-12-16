Products of partition probabilities now return zero for impossible events even
when NumPy raises on underflow and the zero follows a tiny partial product.
PyPhi still raises `FloatingPointError` for a product of positive probabilities
below the smallest normal float.
