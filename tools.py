from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from typing import Union


@tool
def multiply(a: Union[int, float], b: Union[int, float]):
    """ Multiply a and b.

    Args:
        a: First number.
        b: Second number.
    """
    return a * b


@tool
def divide(a: Union[int, float], b: Union[int, float]):
    """ Divide a by b.

    Args:
        a: First number.
        b: Second number.
    """
    return a / b


@tool
def add(nums: list):
    """ Compute the sum of a list of numbers.

    Args:
        nums: A list of numbers.
    Returns:
        sum: The summed number.
    """
    return sum(nums)


@tool
def search(query: str):
    """ Search for additional information on the web.

    Args:
        query
    Returns:
        str
    """
    searcher = DuckDuckGoSearchRun()
    return searcher.invoke(query)


def get_all_tools():
    return [add, search, multiply, divide]


if __name__ == '__main__':
    print(search('How old is Siow Shong Seng?'))
