Hitting & Passage Problems
==========================

| This guide explores when a Markov chain visits particular states and how long it takes to return to the starting state.
| This guide uses a Markov chain to model network traffic at three levels: ``Low``, ``Moderate``, and ``High``.

Model Construction
------------------

Suppose network traffic changes at regular intervals according to this transition matrix:

.. math::

   P = \begin{pmatrix}
      0.50 & 0.50 & 0.00 \\
      0.25 & 0.50 & 0.25 \\
      0.00 & 0.50 & 0.50
   \end{pmatrix}

| Each row represents the current traffic level, and each column represents the next level.
| Traffic can remain unchanged or move to a neighboring level.
| A direct transition between ``Low`` and ``High`` is not possible.

Using PyDTMC, the chain can be created as follows:

.. code-block:: python

   from pydtmc import MarkovChain

   p = [
       [0.50, 0.50, 0.00],
       [0.25, 0.50, 0.25],
       [0.00, 0.50, 0.50]
   ]

   mc = MarkovChain(p, ['Low', 'Moderate', 'High'])

Hitting Probabilities
---------------------

| A **hitting event** occurs when the chain reaches a chosen state for the first time.
| The **hitting probability** is the chance of eventually reaching that state.
| For example, we may ask whether traffic will ever become ``High``.

PyDTMC computes this probability from every possible starting state:

.. code-block:: python

   print(mc.hitting_probabilities('High'))

The result is:

.. code-block:: text

   [1.0, 1.0, 1.0]

| Starting from either ``Low`` or ``Moderate``, traffic eventually reaches ``High`` with probability 1.
| The probability is also 1 when starting at ``High``, because the target has already been reached.
| This does not mean that traffic will remain ``High`` afterward.

Hitting Times
-------------

| The **hitting time** is the number of steps needed to reach a target state for the first time.
| The **mean hitting time** is the expected number of steps until that happens.
| If the chain starts in the target state, its hitting time is zero.

For the ``High`` traffic level, the expected hitting times can be computed as follows:

.. code-block:: python

   print(mc.hitting_times('mean', 'High', conditional=False))

The result is:

.. code-block:: text

   [8.0, 6.0, 0.0]

| Starting from ``Low``, reaching ``High`` takes eight steps on average.
| Starting from ``Moderate``, it takes six steps on average.
| Starting from ``High``, the hitting time is zero.

| With ``conditional=True``, the mean is computed only over paths that eventually reach ``High``.
| In this model, traffic reaches ``High`` with probability 1 from every starting state, so the mean hitting times are unchanged.

| Let :math:`m_L` and :math:`m_M` denote the expected times to reach ``High`` from ``Low`` and ``Moderate``.
| Each transition uses one step, followed by the expected remaining time:

.. math::

   \begin{aligned}
   m_L &= 1 + 0.5m_L + 0.5m_M \\
   m_M &= 1 + 0.25m_L + 0.5m_M
   \end{aligned}

Solving these equations gives :math:`m_L = 8` and :math:`m_M = 6`.

First-Passage Probabilities
---------------------------

| A mean hitting time tells us how long reaching a target takes on average.
| The **first-passage probabilities** instead describe the chance of reaching it for the first time at each step.
| From ``Low``, traffic must pass through ``Moderate`` before reaching ``High``.

The first-passage probabilities for the first four steps are:

.. code-block:: python

   print(mc.first_passage_probabilities(4, 'Low', 'High'))

The result is:

.. code-block:: text

   [0.000000, 0.125000, 0.125000, 0.109375]

| Reaching ``High`` on the first step is impossible.
| The probability of first reaching it on the second step is :math:`0.5 \times 0.25 = 0.125`.

Last Visit Probabilities
------------------------

| First-passage probabilities tell us when traffic first reaches ``High``.
| The **last visit probabilities** tell us when the last visit occurs within a given number of steps.
| Starting from ``Low``, how likely is traffic to be ``High`` on step 3 or 4?

Last visit probabilities can be computed as follows:

.. code-block:: python

   print(mc.last_visit_probabilities(4, 'High', 'Low'))

The result is:

.. code-block:: text

   [0.640625, 0.000000, 0.046875, 0.093750, 0.218750]

| The first entry is the probability of no visits to ``High`` during the four steps.
| The remaining entries give the probabilities that the last visit occurs at steps 1 through 4.

| Traffic first reaches ``High`` on step 2 with probability ``0.125``.
| For this to be the last visit, traffic must move to ``Moderate`` on step 3 and stay below ``High`` on step 4.
| The probability is therefore :math:`0.125 \times 0.50 \times 0.75 = 0.046875`.

| Traffic can be ``High`` on both steps 3 and 4, but only one of them can be the last visit.
| The probability of at least one visit during these two steps is therefore :math:`0.09375 + 0.21875 = 0.3125`.

Commute Times
-------------

| So far, we have considered when traffic reaches ``High`` after starting from ``Low``.
| How long does it take to reach ``High`` and then return to ``Low``?
| The **commute time** between two states is the expected time to complete this round trip.

PyDTMC can compute the mean commute time between two subsets of the state space:

.. code-block:: python

   print(mc.commute_times_between('mean', 'Low', 'High'))

The result is:

.. code-block:: text

   16.0

| The value ``16.0`` represents the expected round-trip time between ``Low`` and ``High``.
| This includes eight expected steps to reach ``High`` and another eight to return to ``Low``.

For individual states, the mean commute time is symmetric and satisfies:

.. math::

   \kappa_{ij} = m_{ij} + m_{ji}

Here, :math:`m_{ij}` is the mean first-passage time from state :math:`i` to state :math:`j`.