# -*- coding: utf-8 -*-

__all__ = [
    'aliased',
    'cached_method',
    'cached_property',
    'interactive_plot',
    'object_mark'
]


###########
# IMPORTS #
###########

# Standard

import copy as _cp
import functools as _ft
import inspect as _ins
import re as _re
import threading as _th
import typing as _tp

# Libraries

import matplotlib.pyplot as _mplp


#############
# VARIABLES #
#############

ILOCK = _th.Lock()


###########
# CLASSES #
###########

class cache_lock:

    """
    A reentrant cache lock that is recreated when deep-copied or unpickled.
    """

    def __init__(self):

        self._lock = _th.RLock()

    def __enter__(self):

        self._lock.acquire()

        return self

    def __exit__(self, *_):

        self._lock.release()

    def __reduce__(self):

        return type(self), ()


# noinspection PyPep8Naming
class cached_property(property):

    """
    A class decorator used for implementing cached properties.
    """

    def __init__(self, fget=None, fset=None, fdel=None, doc=None):

        if fset is not None or fdel is not None:  # pragma: no cover
            raise AttributeError('Cached properties cannot implement set and delete methods.')

        if doc is None and fget is not None:
            doc = fget.__doc__

        super().__init__(fget, fset, fdel, doc)

        self._func = fget
        self._func_name = None

        # noinspection PyTypeChecker
        _ft.update_wrapper(self, fget)

    def __set_name__(self, owner, name):

        if self._func_name is None:
            self._func_name = name
        elif name != self._func_name:  # pragma: no cover
            raise AttributeError('Cached properties cannot be shared among different class members.')

    def __get__(self, instance, owner=None):

        if instance is None:
            return self

        cache = instance.__dict__

        try:
            value = cache[self._func_name]
        except KeyError:

            with ILOCK:
                lock = cache.setdefault('__pydtmc_cache_lock__', cache_lock())

            with lock:
                try:
                    value = cache[self._func_name]
                except KeyError:
                    value = self._func(instance)
                    cache[self._func_name] = value

        if isinstance(value, (bool, bytes, float, int, str, type(None))):
            return value

        return _cp.deepcopy(value)

    def __set__(self, instance, value):

        raise AttributeError('Cached properties cannot be altered.')

    def __delete__(self, instance):

        raise AttributeError('Cached properties cannot be altered.')

    def getter(self, fget):

        raise AttributeError('Cached properties cannot be altered.')  # pragma: no cover

    def setter(self, fset):

        raise AttributeError('Cached properties cannot be altered.')  # pragma: no cover

    def deleter(self, fdel):

        raise AttributeError('Cached properties cannot be altered.')  # pragma: no cover


# noinspection PyPep8Naming
class object_mark:

    """
    A class decorator used for marking methods and properties.
    """

    def __init__(self, aliases=None, instance_generator=False, random_output=False):

        if (aliases is None) and (not instance_generator) and (not random_output):  # pragma: no cover
            raise AttributeError('Object mark decorator must have at least one argument value different than the default one.')

        self.mark_applied = False
        self.aliases = aliases
        self.instance_generator = instance_generator
        self.random_output = random_output

    def __call__[T](self, obj: T) -> T:

        if self.mark_applied:  # pragma: no cover
            return obj

        target: _tp.Any = obj.fget if isinstance(obj, property) else obj

        if self.aliases is not None:
            target._aliases = self.aliases

        if self.instance_generator:
            target._instance_generator = True

        if self.random_output:
            target._random_output = True

        self.mark_applied = True

        return obj


#############
# FUNCTIONS #
#############

# noinspection PyProtectedMember
def aliased(aliased_class):

    """
    A function decorator used for enabling aliases.
    """

    def wrapper_method(func):

        @_ft.wraps(func)
        def inner(self, *args, **kwargs):
            return func(self, *args, **kwargs)

        return inner

    def wrapper_property(prop):

        @_ft.wraps(prop.fget)
        def inner(self):
            return prop.__get__(self, type(self))  # pylint: disable=unnecessary-dunder-call

        return property(inner, doc=prop.__doc__)

    member_names = []
    aliases = {}

    for member_name, member in aliased_class.__dict__.items():

        member_names.append(member_name)

        if isinstance(member, property) and hasattr(member.fget, '_aliases'):
            member_aliases = member.fget._aliases
        elif hasattr(member, '_aliases'):
            member_aliases = member._aliases
        else:
            member_aliases = None

        if member_aliases is not None:
            aliases[member] = member_aliases

    if len(aliases) > 0:

        aliases_flat = [a for member_aliases in aliases.values() for a in member_aliases]

        if len(set(aliases_flat)) < len(aliases_flat):
            raise AttributeError('Aliases must be unique and cannot be shared among different class members.')

        if any(not _re.search(r'^[a-z][\da-z]*(?:_[\da-z]+)*$', a) for a in aliases_flat):
            raise AttributeError('Aliases cannot start with an underscore character and must be compliant with PEP8 naming conventions.')

        if any(a in member_names for a in aliases_flat):
            raise AttributeError('Aliases cannot be equal to existing class members.')

        for member, member_aliases in aliases.items():

            if isinstance(member, property):
                member_wrapped = wrapper_property(member)
            else:
                member_wrapped = wrapper_method(member)

            for member_alias in member_aliases:
                setattr(aliased_class, member_alias, member_wrapped)

    return aliased_class


def cached_method(func):

    signature = _ins.signature(func)
    cache_name = f'__pydtmc_cached_method_{func.__name__}__'

    @_ft.wraps(func)
    def wrapper(self, *args, **kwargs):

        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()

        arguments = tuple(value for name, value in bound.arguments.items() if name != 'self')

        if any(type(value) not in (bool, bytes, float, int, str, type(None)) for value in arguments):
            return _cp.deepcopy(func(self, *args, **kwargs))

        arguments = tuple((type(value), value) for value in arguments)

        cache = self.__dict__

        try:
            results = cache[cache_name]
            value = results[arguments]
        except KeyError:

            with ILOCK:
                lock = cache.setdefault('__pydtmc_cache_lock__', cache_lock())

            with lock:

                results = cache.setdefault(cache_name, {})

                try:
                    value = results[arguments]
                except KeyError:
                    value = func(self, *args, **kwargs)
                    results[arguments] = value

        if isinstance(value, (bool, bytes, float, int, str, type(None))):
            return value

        return _cp.deepcopy(value)

    return wrapper


def interactive_plot(func):

    @_ft.wraps(func)
    def wrapper(*args, **kwargs):

        was_interactive = _mplp.isinteractive()

        with _mplp.ioff():
            result = func(*args, **kwargs)

        if was_interactive:  # pragma: no cover
            result[0].show()

        return result

    return wrapper
