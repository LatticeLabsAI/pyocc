"""
Constraint classes for parametric CAD operations.
"""

from enum import Enum, auto
from typing import List, Optional, Tuple, Union, Any

from .edge import Edge
from .vertex import Vertex


class ConstraintType(Enum):
    """Types of constraints that can be applied to sketch entities."""
    COINCIDENT = auto()
    HORIZONTAL = auto()
    VERTICAL = auto()
    PARALLEL = auto()
    PERPENDICULAR = auto()
    TANGENT = auto()
    DISTANCE = auto()
    ANGLE = auto()
    EQUAL = auto()
    MIDPOINT = auto()
    FIXED = auto()
    SYMMETRIC = auto()
    RADIUS = auto()
    DIAMETER = auto()


class Constraint:
    """
    A constraint that can be applied to sketch entities.
    """
    
    def __init__(self, 
                 constraint_type: ConstraintType,
                 entities: List[Union[Edge, Vertex]],
                 value: Optional[float] = None,
                 reference: Optional[Any] = None):
        """
        Initialize a constraint.
        
        Args:
            constraint_type: The type of constraint
            entities: The entities to constrain
            value: The value of the constraint (e.g., distance, angle)
            reference: Reference entity or point for certain constraints
        """
        self.constraint_type = constraint_type
        self.entities = entities
        self.value = value
        self.reference = reference
        self._validate()
    
    def _validate(self):
        """Validate that the constraint is properly defined."""
        # Check that we have the right number of entities for the constraint type
        if self.constraint_type in [ConstraintType.COINCIDENT, ConstraintType.TANGENT]:
            if len(self.entities) != 2:
                raise ValueError(f"{self.constraint_type.name} constraint requires exactly 2 entities")
        
        elif self.constraint_type in [ConstraintType.HORIZONTAL, ConstraintType.VERTICAL]:
            if len(self.entities) != 1:
                raise ValueError(f"{self.constraint_type.name} constraint requires exactly 1 entity")
        
        elif self.constraint_type in [ConstraintType.DISTANCE, ConstraintType.ANGLE]:
            if len(self.entities) not in [1, 2]:
                raise ValueError(f"{self.constraint_type.name} constraint requires 1 or 2 entities")
            if self.value is None:
                raise ValueError(f"{self.constraint_type.name} constraint requires a value")
        
        elif self.constraint_type in [ConstraintType.RADIUS, ConstraintType.DIAMETER]:
            if len(self.entities) != 1:
                raise ValueError(f"{self.constraint_type.name} constraint requires exactly 1 entity")
            if self.value is None:
                raise ValueError(f"{self.constraint_type.name} constraint requires a value")
    
    @classmethod
    def coincident(cls, entity1: Union[Edge, Vertex], entity2: Union[Edge, Vertex]) -> "Constraint":
        """
        Create a coincident constraint between two entities.
        
        Args:
            entity1: First entity
            entity2: Second entity
            
        Returns:
            A coincident constraint
        """
        return cls(ConstraintType.COINCIDENT, [entity1, entity2])
    
    @classmethod
    def horizontal(cls, edge: Edge) -> "Constraint":
        """
        Create a horizontal constraint for an edge.
        
        Args:
            edge: The edge to constrain
            
        Returns:
            A horizontal constraint
        """
        return cls(ConstraintType.HORIZONTAL, [edge])
    
    @classmethod
    def vertical(cls, edge: Edge) -> "Constraint":
        """
        Create a vertical constraint for an edge.
        
        Args:
            edge: The edge to constrain
            
        Returns:
            A vertical constraint
        """
        return cls(ConstraintType.VERTICAL, [edge])
    
    @classmethod
    def parallel(cls, edge1: Edge, edge2: Edge) -> "Constraint":
        """
        Create a parallel constraint between two edges.
        
        Args:
            edge1: First edge
            edge2: Second edge
            
        Returns:
            A parallel constraint
        """
        return cls(ConstraintType.PARALLEL, [edge1, edge2])
    
    @classmethod
    def perpendicular(cls, edge1: Edge, edge2: Edge) -> "Constraint":
        """
        Create a perpendicular constraint between two edges.
        
        Args:
            edge1: First edge
            edge2: Second edge
            
        Returns:
            A perpendicular constraint
        """
        return cls(ConstraintType.PERPENDICULAR, [edge1, edge2])
    
    @classmethod
    def tangent(cls, entity1: Edge, entity2: Edge) -> "Constraint":
        """
        Create a tangent constraint between two edges.
        
        Args:
            entity1: First edge
            entity2: Second edge
            
        Returns:
            A tangent constraint
        """
        return cls(ConstraintType.TANGENT, [entity1, entity2])
    
    @classmethod
    def distance(cls, entity1: Union[Edge, Vertex], 
                entity2: Optional[Union[Edge, Vertex]] = None, 
                distance: float = 0.0) -> "Constraint":
        """
        Create a distance constraint.
        
        Args:
            entity1: First entity
            entity2: Second entity (optional)
            distance: The distance value
            
        Returns:
            A distance constraint
        """
        entities = [entity1] if entity2 is None else [entity1, entity2]
        return cls(ConstraintType.DISTANCE, entities, distance)
    
    @classmethod
    def angle(cls, edge1: Edge, edge2: Edge, angle: float) -> "Constraint":
        """
        Create an angle constraint between two edges.
        
        Args:
            edge1: First edge
            edge2: Second edge
            angle: The angle value in degrees
            
        Returns:
            An angle constraint
        """
        return cls(ConstraintType.ANGLE, [edge1, edge2], angle)
    
    @classmethod
    def radius(cls, edge: Edge, radius: float) -> "Constraint":
        """
        Create a radius constraint for an arc or circle.
        
        Args:
            edge: The arc or circle edge
            radius: The radius value
            
        Returns:
            A radius constraint
        """
        return cls(ConstraintType.RADIUS, [edge], radius)
    
    def __str__(self) -> str:
        """String representation of the constraint."""
        entities_str = ", ".join(str(e) for e in self.entities)
        value_str = f", value={self.value}" if self.value is not None else ""
        return f"{self.constraint_type.name}({entities_str}{value_str})" 