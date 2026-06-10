"""
Abstract Syntax Tree (AST) for ParaQL query parsing.

This module provides a complete AST system for parsing ParaQL queries,
including enums for query types, operators, and dataclasses for all
query components.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class QueryType(Enum):
    """Types of ParaQL queries."""
    SELECT = "SELECT"
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    CREATE = "CREATE"
    DROP = "DROP"


class OperatorType(Enum):
    """Types of operators in ParaQL expressions."""
    EQUAL = "="
    NOT_EQUAL = "!="
    LESS_THAN = "<"
    LESS_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_EQUAL = ">="
    LIKE = "LIKE"
    IN = "IN"
    NOT_IN = "NOT IN"
    IS_NULL = "IS NULL"
    IS_NOT_NULL = "IS NOT NULL"
    AND = "AND"
    OR = "OR"
    NOT = "NOT"


class AggregationType(Enum):
    """Types of aggregation functions."""
    COUNT = "COUNT"
    SUM = "SUM"
    AVG = "AVG"
    MIN = "MIN"
    MAX = "MAX"
    DISTINCT = "DISTINCT"


class JoinType(Enum):
    """Types of joins."""
    INNER = "INNER"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    FULL = "FULL"
    CROSS = "CROSS"


@dataclass
class Expression(ABC):
    """Base class for all expressions."""
    
    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert expression to dictionary representation."""
        pass
    
    @abstractmethod
    def __str__(self) -> str:
        """Convert expression to string representation."""
        pass


@dataclass
class Literal(Expression):
    """Literal value expression."""
    value: Any
    type: str = "literal"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "value": self.value
        }
    
    def __str__(self) -> str:
        if isinstance(self.value, str):
            return f"'{self.value}'"
        return str(self.value)


@dataclass
class ColumnReference(Expression):
    """Column reference expression."""
    name: str
    table: Optional[str] = None
    type: str = "column"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "name": self.name,
            "table": self.table
        }
    
    def __str__(self) -> str:
        if self.table:
            return f"{self.table}.{self.name}"
        return self.name


@dataclass
class BinaryExpression(Expression):
    """Binary operator expression."""
    left: Expression
    operator: OperatorType
    right: Expression
    type: str = "binary"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "left": self.left.to_dict(),
            "operator": self.operator.value,
            "right": self.right.to_dict()
        }
    
    def __str__(self) -> str:
        return f"({self.left} {self.operator.value} {self.right})"


@dataclass
class UnaryExpression(Expression):
    """Unary operator expression."""
    operator: OperatorType
    operand: Expression
    type: str = "unary"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "operator": self.operator.value,
            "operand": self.operand.to_dict()
        }
    
    def __str__(self) -> str:
        return f"{self.operator.value} {self.operand}"


@dataclass
class FunctionCall(Expression):
    """Function call expression."""
    name: str
    arguments: List[Expression]
    type: str = "function"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "name": self.name,
            "arguments": [arg.to_dict() for arg in self.arguments]
        }
    
    def __str__(self) -> str:
        args_str = ", ".join(str(arg) for arg in self.arguments)
        return f"{self.name}({args_str})"


@dataclass
class AggregationExpression(Expression):
    """Aggregation function expression."""
    function: AggregationType
    argument: Expression
    distinct: bool = False
    type: str = "aggregation"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "function": self.function.value,
            "argument": self.argument.to_dict(),
            "distinct": self.distinct
        }
    
    def __str__(self) -> str:
        distinct_str = "DISTINCT " if self.distinct else ""
        return f"{self.function.value}({distinct_str}{self.argument})"


@dataclass
class SelectClause:
    """SELECT clause of a query."""
    expressions: List[Expression]
    distinct: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "select",
            "expressions": [expr.to_dict() for expr in self.expressions],
            "distinct": self.distinct
        }
    
    def __str__(self) -> str:
        distinct_str = "DISTINCT " if self.distinct else ""
        expressions_str = ", ".join(str(expr) for expr in self.expressions)
        return f"SELECT {distinct_str}{expressions_str}"


@dataclass
class FromClause:
    """FROM clause of a query."""
    tables: List[Dict[str, Any]]  # List of table references with optional aliases
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "from",
            "tables": self.tables
        }
    
    def __str__(self) -> str:
        tables_str = ", ".join(
            f"{table['name']} AS {table['alias']}" if table.get('alias') else table['name']
            for table in self.tables
        )
        return f"FROM {tables_str}"


@dataclass
class JoinClause:
    """JOIN clause of a query."""
    join_type: JoinType
    table: str
    alias: Optional[str] = None
    condition: Optional[Expression] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "join",
            "join_type": self.join_type.value,
            "table": self.table,
            "alias": self.alias,
            "condition": self.condition.to_dict() if self.condition else None
        }
    
    def __str__(self) -> str:
        alias_str = f" AS {self.alias}" if self.alias else ""
        condition_str = f" ON {self.condition}" if self.condition else ""
        return f"{self.join_type.value} JOIN {self.table}{alias_str}{condition_str}"


@dataclass
class WhereClause:
    """WHERE clause of a query."""
    condition: Expression
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "where",
            "condition": self.condition.to_dict()
        }
    
    def __str__(self) -> str:
        return f"WHERE {self.condition}"


@dataclass
class GroupByClause:
    """GROUP BY clause of a query."""
    expressions: List[Expression]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "group_by",
            "expressions": [expr.to_dict() for expr in self.expressions]
        }
    
    def __str__(self) -> str:
        expressions_str = ", ".join(str(expr) for expr in self.expressions)
        return f"GROUP BY {expressions_str}"


@dataclass
class HavingClause:
    """HAVING clause of a query."""
    condition: Expression
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "having",
            "condition": self.condition.to_dict()
        }
    
    def __str__(self) -> str:
        return f"HAVING {self.condition}"


@dataclass
class OrderByClause:
    """ORDER BY clause of a query."""
    expressions: List[Dict[str, Any]]  # List of {expression, direction} dicts
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "order_by",
            "expressions": self.expressions
        }
    
    def __str__(self) -> str:
        expressions_str = ", ".join(
            f"{expr['expression']} {expr['direction']}" if 'direction' in expr else str(expr['expression'])
            for expr in self.expressions
        )
        return f"ORDER BY {expressions_str}"


@dataclass
class LimitClause:
    """LIMIT clause of a query."""
    limit: int
    offset: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "limit",
            "limit": self.limit,
            "offset": self.offset
        }
    
    def __str__(self) -> str:
        if self.offset:
            return f"LIMIT {self.limit} OFFSET {self.offset}"
        return f"LIMIT {self.limit}"


@dataclass
class Query:
    """Complete ParaQL query representation."""
    query_type: QueryType
    select: Optional[SelectClause] = None
    from_clause: Optional[FromClause] = None
    joins: List[JoinClause] = field(default_factory=list)
    where: Optional[WhereClause] = None
    group_by: Optional[GroupByClause] = None
    having: Optional[HavingClause] = None
    order_by: Optional[OrderByClause] = None
    limit: Optional[LimitClause] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type.value,
            "select": self.select.to_dict() if self.select else None,
            "from": self.from_clause.to_dict() if self.from_clause else None,
            "joins": [join.to_dict() for join in self.joins],
            "where": self.where.to_dict() if self.where else None,
            "group_by": self.group_by.to_dict() if self.group_by else None,
            "having": self.having.to_dict() if self.having else None,
            "order_by": self.order_by.to_dict() if self.order_by else None,
            "limit": self.limit.to_dict() if self.limit else None
        }
    
    def __str__(self) -> str:
        parts = []
        
        if self.select:
            parts.append(str(self.select))
        
        if self.from_clause:
            parts.append(str(self.from_clause))
        
        for join in self.joins:
            parts.append(str(join))
        
        if self.where:
            parts.append(str(self.where))
        
        if self.group_by:
            parts.append(str(self.group_by))
        
        if self.having:
            parts.append(str(self.having))
        
        if self.order_by:
            parts.append(str(self.order_by))
        
        if self.limit:
            parts.append(str(self.limit))
        
        return " ".join(parts)


class QueryParser:
    """Parser for ParaQL queries."""
    
    def __init__(self):
        self.tokens: List[str] = []
        self.current: int = 0
    
    def parse(self, query_string: str) -> Query:
        """Parse a ParaQL query string into an AST."""
        self.tokens = self._tokenize(query_string)
        self.current = 0
        return self._parse_query()
    
    def _tokenize(self, query_string: str) -> List[str]:
        """Tokenize the query string."""
        # Remove extra whitespace and split on keywords
        query = re.sub(r'\s+', ' ', query_string.strip())
        
        # Split on SQL keywords while preserving them
        keywords = [
            'SELECT', 'FROM', 'WHERE', 'JOIN', 'ON', 'GROUP BY', 'HAVING', 
            'ORDER BY', 'LIMIT', 'OFFSET', 'DISTINCT', 'AND', 'OR', 'NOT',
            'INNER', 'LEFT', 'RIGHT', 'FULL', 'CROSS', 'AS'
        ]
        
        tokens = []
        current = query
        
        for keyword in sorted(keywords, key=len, reverse=True):
            pattern = rf'\b{re.escape(keyword)}\b'
            parts = re.split(pattern, current, flags=re.IGNORECASE)
            if len(parts) > 1:
                for i, part in enumerate(parts):
                    if part.strip():
                        tokens.extend(self._split_on_operators(part.strip()))
                    if i < len(parts) - 1:
                        tokens.append(keyword.upper())
                break
        else:
            tokens = self._split_on_operators(current)
        
        return [token for token in tokens if token.strip()]
    
    def _split_on_operators(self, text: str) -> List[str]:
        """Split text on operators."""
        operators = ['=', '!=', '<', '<=', '>', '>=', '(', ')', ',', '.']
        result = []
        current = text
        
        for op in operators:
            parts = current.split(op)
            if len(parts) > 1:
                new_parts = []
                for i, part in enumerate(parts):
                    if part.strip():
                        new_parts.append(part.strip())
                    if i < len(parts) - 1:
                        new_parts.append(op)
                current = ' '.join(new_parts)
        
        return [str(item) for item in current.split()]
    
    def _parse_query(self) -> Query:
        """Parse the complete query."""
        if self.current >= len(self.tokens):
            raise ValueError("Unexpected end of query")
        
        # Determine query type
        query_type = self._parse_query_type()
        
        # Parse SELECT clause
        select_clause = None
        if query_type == QueryType.SELECT:
            select_clause = self._parse_select()
        
        # Parse FROM clause
        from_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'FROM':
            from_clause = self._parse_from()
        
        # Parse JOIN clauses
        joins = []
        while True:
            peek_token = self._peek()
            if peek_token and peek_token.upper() in ['INNER', 'LEFT', 'RIGHT', 'FULL', 'CROSS']:
                joins.append(self._parse_join())
            else:
                break
        
        # Parse WHERE clause
        where_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'WHERE':
            where_clause = self._parse_where()
        
        # Parse GROUP BY clause
        group_by_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'GROUP':
            group_by_clause = self._parse_group_by()
        
        # Parse HAVING clause
        having_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'HAVING':
            having_clause = self._parse_having()
        
        # Parse ORDER BY clause
        order_by_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'ORDER':
            order_by_clause = self._parse_order_by()
        
        # Parse LIMIT clause
        limit_clause = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'LIMIT':
            limit_clause = self._parse_limit()
        
        return Query(
            query_type=query_type,
            select=select_clause,
            from_clause=from_clause,
            joins=joins,
            where=where_clause,
            group_by=group_by_clause,
            having=having_clause,
            order_by=order_by_clause,
            limit=limit_clause
        )
    
    def _parse_query_type(self) -> QueryType:
        """Parse the query type."""
        if self.current >= len(self.tokens):
            raise ValueError("Expected query type but found end of input")
        
        token = self.tokens[self.current].upper()
        self.current += 1
        
        if token == 'SELECT':
            return QueryType.SELECT
        elif token == 'INSERT':
            return QueryType.INSERT
        elif token == 'UPDATE':
            return QueryType.UPDATE
        elif token == 'DELETE':
            return QueryType.DELETE
        elif token == 'CREATE':
            return QueryType.CREATE
        elif token == 'DROP':
            return QueryType.DROP
        else:
            raise ValueError(f"Unknown query type: {token}")
    
    def _parse_select(self) -> SelectClause:
        """Parse SELECT clause."""
        if self.current >= len(self.tokens):
            raise ValueError("Expected SELECT but found end of input")
        
        distinct = False
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'DISTINCT':
            distinct = True
            self.current += 1
        
        expressions = []
        while self.current < len(self.tokens):
            peek_token = self._peek()
            if not peek_token or peek_token.upper() == 'FROM':
                break
            
            if expressions and peek_token == ',':
                self.current += 1  # Skip comma
            
            expr = self._parse_expression()
            expressions.append(expr)
        
        if not expressions:
            raise ValueError("SELECT clause must have at least one expression")
        
        return SelectClause(expressions=expressions, distinct=distinct)
    
    def _parse_from(self) -> FromClause:
        """Parse FROM clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'FROM':
            raise ValueError("Expected FROM keyword")
        
        self.current += 1  # Skip FROM
        
        tables = []
        while self.current < len(self.tokens):
            peek_token = self._peek()
            if not peek_token or peek_token.upper() in ['WHERE', 'GROUP', 'ORDER', 'LIMIT', 'INNER', 'LEFT', 'RIGHT', 'FULL', 'CROSS']:
                break
            
            if tables and peek_token == ',':
                self.current += 1  # Skip comma
            
            table_name = self._peek()
            if not table_name:
                raise ValueError("Expected table name")
            
            self.current += 1
            alias = None
            
            peek_token = self._peek()
            if peek_token and peek_token.upper() == 'AS':
                self.current += 1  # Skip AS
                peek_token = self._peek()
                if peek_token:
                    alias = peek_token
                    self.current += 1
                else:
                    raise ValueError("Expected alias after AS")
            
            tables.append({"name": table_name, "alias": alias})
        
        if not tables:
            raise ValueError("FROM clause must have at least one table")
        
        return FromClause(tables=tables)
    
    def _parse_join(self) -> JoinClause:
        """Parse JOIN clause."""
        if self.current >= len(self.tokens):
            raise ValueError("Expected JOIN but found end of input")
        
        join_type = JoinType.INNER
        token = self._peek()
        if not token:
            raise ValueError("Expected join type")
        
        token_upper = token.upper()
        if token_upper == 'INNER':
            join_type = JoinType.INNER
            self.current += 1
        elif token_upper == 'LEFT':
            join_type = JoinType.LEFT
            self.current += 1
        elif token_upper == 'RIGHT':
            join_type = JoinType.RIGHT
            self.current += 1
        elif token_upper == 'FULL':
            join_type = JoinType.FULL
            self.current += 1
        elif token_upper == 'CROSS':
            join_type = JoinType.CROSS
            self.current += 1
        
        peek_token = self._peek()
        if not peek_token or peek_token.upper() != 'JOIN':
            raise ValueError("Expected JOIN keyword")
        
        self.current += 1  # Skip JOIN
        
        if self.current >= len(self.tokens):
            raise ValueError("Expected table name after JOIN")
        
        table_name = self._peek()
        if not table_name:
            raise ValueError("Expected table name after JOIN")
        
        self.current += 1
        
        alias = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'AS':
            self.current += 1  # Skip AS
            peek_token = self._peek()
            if peek_token:
                alias = peek_token
                self.current += 1
            else:
                raise ValueError("Expected alias after AS")
        
        condition = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'ON':
            self.current += 1  # Skip ON
            condition = self._parse_expression()
        
        return JoinClause(join_type=join_type, table=table_name, alias=alias, condition=condition)
    
    def _parse_where(self) -> WhereClause:
        """Parse WHERE clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'WHERE':
            raise ValueError("Expected WHERE keyword")
        
        self.current += 1  # Skip WHERE
        
        if self.current >= len(self.tokens):
            raise ValueError("Expected condition after WHERE")
        
        condition = self._parse_expression()
        return WhereClause(condition=condition)
    
    def _parse_group_by(self) -> GroupByClause:
        """Parse GROUP BY clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'GROUP':
            raise ValueError("Expected GROUP keyword")
        
        self.current += 1  # Skip GROUP
        
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'BY':
            raise ValueError("Expected BY keyword")
        
        self.current += 1  # Skip BY
        
        expressions = []
        while self.current < len(self.tokens):
            peek_token = self._peek()
            if not peek_token or peek_token.upper() in ['HAVING', 'ORDER', 'LIMIT']:
                break
            
            if expressions and peek_token == ',':
                self.current += 1  # Skip comma
            
            expr = self._parse_expression()
            expressions.append(expr)
        
        if not expressions:
            raise ValueError("GROUP BY clause must have at least one expression")
        
        return GroupByClause(expressions=expressions)
    
    def _parse_having(self) -> HavingClause:
        """Parse HAVING clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'HAVING':
            raise ValueError("Expected HAVING keyword")
        
        self.current += 1  # Skip HAVING
        
        if self.current >= len(self.tokens):
            raise ValueError("Expected condition after HAVING")
        
        condition = self._parse_expression()
        return HavingClause(condition=condition)
    
    def _parse_order_by(self) -> OrderByClause:
        """Parse ORDER BY clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'ORDER':
            raise ValueError("Expected ORDER keyword")
        
        self.current += 1  # Skip ORDER
        
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'BY':
            raise ValueError("Expected BY keyword")
        
        self.current += 1  # Skip BY
        
        expressions = []
        while self.current < len(self.tokens):
            peek_token = self._peek()
            if not peek_token or peek_token.upper() == 'LIMIT':
                break
            
            if expressions and peek_token == ',':
                self.current += 1  # Skip comma
            
            expr = self._parse_expression()
            direction = "ASC"
            
            peek_token = self._peek()
            if peek_token and peek_token.upper() in ['ASC', 'DESC']:
                direction = peek_token.upper()
                self.current += 1
            
            expressions.append({"expression": expr, "direction": direction})
        
        if not expressions:
            raise ValueError("ORDER BY clause must have at least one expression")
        
        return OrderByClause(expressions=expressions)
    
    def _parse_limit(self) -> LimitClause:
        """Parse LIMIT clause."""
        if self.current >= len(self.tokens) or self.tokens[self.current].upper() != 'LIMIT':
            raise ValueError("Expected LIMIT keyword")
        
        self.current += 1  # Skip LIMIT
        
        if self.current >= len(self.tokens):
            raise ValueError("Expected number after LIMIT")
        
        limit_token = self._peek()
        if not limit_token:
            raise ValueError("Expected number after LIMIT")
        
        try:
            limit = int(limit_token)
            self.current += 1
        except ValueError:
            raise ValueError("LIMIT must be a number")
        
        offset = None
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'OFFSET':
            self.current += 1  # Skip OFFSET
            
            if self.current >= len(self.tokens):
                raise ValueError("Expected number after OFFSET")
            
            offset_token = self._peek()
            if not offset_token:
                raise ValueError("Expected number after OFFSET")
            
            try:
                offset = int(offset_token)
                self.current += 1
            except ValueError:
                raise ValueError("OFFSET must be a number")
        
        return LimitClause(limit=limit, offset=offset)
    
    def _parse_expression(self) -> Expression:
        """Parse an expression."""
        if self.current >= len(self.tokens):
            raise ValueError("Expected expression but found end of input")
        
        token = self._peek()
        if not token:
            raise ValueError("Expected expression but found end of input")
        
        # Check for literal values
        if token.startswith("'") and token.endswith("'"):
            self.current += 1
            return Literal(value=token[1:-1])
        
        if token.isdigit() or (token.startswith('-') and token[1:].isdigit()):
            self.current += 1
            return Literal(value=int(token))
        
        if token.replace('.', '').isdigit():
            self.current += 1
            return Literal(value=float(token))
        
        # Check for function calls
        peek_token = self._peek(1)
        if peek_token and peek_token == '(':
            return self._parse_function_call()
        
        # Check for aggregation functions
        token_upper = token.upper()
        if token_upper in [agg.value for agg in AggregationType]:
            return self._parse_aggregation()
        
        # Check for operators
        if token in ['NOT', '!']:
            return self._parse_unary_expression()
        
        # Default to column reference
        return self._parse_column_reference()
    
    def _parse_function_call(self) -> FunctionCall:
        """Parse a function call."""
        name = self._peek()
        if not name:
            raise ValueError("Expected function name")
        
        self.current += 1  # Skip function name
        
        peek_token = self._peek()
        if peek_token != '(':
            raise ValueError("Expected '(' after function name")
        
        self.current += 1  # Skip '('
        
        arguments = []
        while self.current < len(self.tokens):
            peek_token = self._peek()
            if not peek_token or peek_token == ')':
                break
            
            if arguments and peek_token == ',':
                self.current += 1  # Skip comma
            
            arg = self._parse_expression()
            arguments.append(arg)
        
        peek_token = self._peek()
        if peek_token != ')':
            raise ValueError("Expected ')' to close function call")
        
        self.current += 1  # Skip ')'
        
        return FunctionCall(name=name, arguments=arguments)
    
    def _parse_aggregation(self) -> AggregationExpression:
        """Parse an aggregation function."""
        func_name = self._peek()
        if not func_name:
            raise ValueError("Expected aggregation function name")
        
        func_name_upper = func_name.upper()
        self.current += 1
        
        distinct = False
        peek_token = self._peek()
        if peek_token and peek_token.upper() == 'DISTINCT':
            distinct = True
            self.current += 1
        
        peek_token = self._peek()
        if peek_token != '(':
            raise ValueError("Expected '(' after aggregation function")
        
        self.current += 1  # Skip '('
        
        argument = self._parse_expression()
        
        peek_token = self._peek()
        if peek_token != ')':
            raise ValueError("Expected ')' to close aggregation function")
        
        self.current += 1  # Skip ')'
        
        try:
            func = AggregationType(func_name_upper)
        except ValueError:
            raise ValueError(f"Unknown aggregation function: {func_name_upper}")
        
        return AggregationExpression(function=func, argument=argument, distinct=distinct)
    
    def _parse_unary_expression(self) -> UnaryExpression:
        """Parse a unary expression."""
        operator = self._peek()
        if not operator:
            raise ValueError("Expected unary operator")
        
        self.current += 1
        
        if operator.upper() == 'NOT':
            op = OperatorType.NOT
        else:
            raise ValueError(f"Unknown unary operator: {operator}")
        
        operand = self._parse_expression()
        return UnaryExpression(operator=op, operand=operand)
    
    def _parse_column_reference(self) -> ColumnReference:
        """Parse a column reference."""
        if self.current >= len(self.tokens):
            raise ValueError("Expected column name but found end of input")
        
        name = self._peek()
        if not name:
            raise ValueError("Expected column name but found end of input")
        
        self.current += 1
        
        table = None
        peek_token = self._peek()
        if peek_token == '.':
            self.current += 1  # Skip '.'
            if self.current >= len(self.tokens):
                raise ValueError("Expected column name after '.'")
            table = name
            name = self._peek()
            if not name:
                raise ValueError("Expected column name after '.'")
            self.current += 1
        
        return ColumnReference(name=name, table=table)
    
    def _peek(self, offset: int = 0) -> Optional[str]:
        """Peek at the next token without consuming it."""
        if self.current + offset >= len(self.tokens):
            return None
        return self.tokens[self.current + offset]


def parse_query(query_string: str) -> Query:
    """Parse a ParaQL query string."""
    parser = QueryParser()
    return parser.parse(query_string)


def query_to_dict(query: Query) -> Dict[str, Any]:
    """Convert a Query object to dictionary representation."""
    return query.to_dict()


def query_to_string(query: Query) -> str:
    """Convert a Query object to string representation."""
    return str(query)


# Convenience functions for creating expressions
def literal(value: Any) -> Literal:
    """Create a literal expression."""
    return Literal(value)


def column(name: str, table: Optional[str] = None) -> ColumnReference:
    """Create a column reference expression."""
    return ColumnReference(name, table)


def function(name: str, *arguments: Expression) -> FunctionCall:
    """Create a function call expression."""
    return FunctionCall(name, list(arguments))


def aggregate(func: AggregationType, argument: Expression, distinct: bool = False) -> AggregationExpression:
    """Create an aggregation expression."""
    return AggregationExpression(func, argument, distinct)


def binary_op(left: Expression, operator: OperatorType, right: Expression) -> BinaryExpression:
    """Create a binary expression."""
    return BinaryExpression(left, operator, right)


def unary_op(operator: OperatorType, operand: Expression) -> UnaryExpression:
    """Create a unary expression."""
    return UnaryExpression(operator, operand)
