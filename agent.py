

class Agent:
    def __init__(self, source: int, target: int, next: int = None):
        """
        Docstring for __init__
        
        :param self: Description
        :param source: Index of source nocde
        :type source: int
        :param target: Index of target node
        :type target: int
        """
        self.source = source
        self.target = target
        self.next = next
        self.arrival_time = None