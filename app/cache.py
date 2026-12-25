from collections import OrderedDict

from app.backends import Prediction


class LRUCache:
    def __init__(self, size: int):
        self.size = size
        self.items: OrderedDict[str, Prediction] = OrderedDict()

    def get(self, text: str) -> Prediction | None:
        prediction = self.items.get(text)
        if prediction is not None:
            self.items.move_to_end(text)
        return prediction

    def put(self, text: str, prediction: Prediction):
        self.items[text] = prediction
        self.items.move_to_end(text)
        if len(self.items) > self.size:
            self.items.popitem(last=False)
