Hitting & Passage Problems
==========================

| This guide explores when a Markov chain reaches a target state and how long it takes to return to the starting state.
| The example models network traffic at three levels: ``Low``, ``Moderate``, and ``High``.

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
| The **hitting probability** is the chance of reaching that state within a given number of steps or eventually.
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

| Now suppose we want to know whether traffic reaches ``High`` within four steps.
| The ``steps`` parameter sets this limit:

.. code-block:: python

   print(mc.hitting_probabilities('High', steps=4))

The result is:

.. code-block:: text

   [0.359375, 0.546875, 1.000000]

| Starting from ``Low``, the probability of reaching ``High`` by the fourth step is ``0.359375``.
| Traffic may reach ``High`` earlier and leave it before step 4.

| Starting from ``Moderate``, what is the probability that traffic reaches ``Low`` before ``High`` within the next two steps?
| With ``by_target=True``, the method reports the probability of reaching each target first:

.. code-block:: python

   print(mc.hitting_probabilities(['Low', 'High'], steps=2, by_target=True))

The result is:

.. code-block:: text

   [[1.000, 0.000],
    [0.375, 0.375],
    [0.000, 1.000]]

| Each row represents a starting level; columns show the probabilities of reaching ``Low`` or ``High`` first.
| Starting at either target counts as an immediate hit.

| From ``Moderate``, traffic has a ``0.375`` chance of reaching ``Low`` first and the same chance of reaching ``High`` first.
| The remaining ``0.25`` is the probability of staying at ``Moderate`` for both steps.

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
| Summing the four first-passage probabilities gives ``0.359375``, the probability of reaching ``High`` by step 4.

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

| Starting from ``Low``, traffic takes 8 steps on average to reach ``High``.
| How long does it take to reach ``High`` and then return to ``Low``?
| The **commute time** between two states is the expected number of steps needed to complete this round trip.

PyDTMC computes the mean commute time as follows:

.. code-block:: python

   print(mc.commute_times_between('mean', 'Low', 'High'))

The result is:

.. code-block:: text

   16.0

| The round trip takes 16 steps on average.
| The transition probabilities are symmetric under an exchange of ``Low`` and ``High``, so the return trip also takes 8 steps on average.

| More generally, let :math:`m_{ij}` be the mean first-passage time from state :math:`i` to a different state :math:`j`.
| The mean commute time is the sum of the two mean first-passage times:

.. math::

   \kappa_{ij} = m_{ij} + m_{ji}

| A round trip includes one journey in each direction, regardless of the starting state.
| The mean commute time is therefore the same in both cases, even if the two journeys take different amounts of time on average.